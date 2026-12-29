// SPDX-License-Identifier: MIT
// Hierarchical 1M-Token (1,048,576) Full-Retention KV Tier (GDDR6 RAM Ring + NVMe SSD Page Store)
// with Exact Sub-Grouped Multi-Span Quest (min_K, max_K) FP16 Page-Landmark Top-K GPU Pager
// for Muse-Glimmer-1.5-30B Dual-PS5 (13 NoPE Global Attention Layers + 39 SWA-2048 Layers).
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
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

#if (defined(__PROSPERO__) || defined(__ORBIS__) || __has_include(<ps5platform/kernel.h>)) && (defined(__unix__) || defined(__FreeBSD__))
#define GLIMMER15_KV1M_HAS_PS5_DIRECT_MEM 1
#include <ps5platform/kernel.h>
#else
#define GLIMMER15_KV1M_HAS_PS5_DIRECT_MEM 0
#endif

namespace glimmer15 {

struct PageHash128 {
    std::uint64_t lo = 0ull;
    std::uint64_t hi = 0ull;

    bool operator==(const PageHash128 & o) const noexcept {
        return lo == o.lo && hi == o.hi;
    }
    bool operator!=(const PageHash128 & o) const noexcept {
        return !(*this == o);
    }
    bool valid() const noexcept {
        return (lo | hi) != 0ull;
    }
};
static_assert(sizeof(PageHash128) == 16u, "PageHash128 must be 16 bytes");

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
    std::size_t (*get_swa_size)(void * ctx) = nullptr;
    std::size_t (*read_swa_state)(void * ctx, void * dst, std::size_t dst_cap) = nullptr;
    bool (*write_swa_state)(void * ctx, const void * src, std::size_t nbytes, std::int32_t trim_pos) = nullptr;
};

struct Glimmer1mTieredKvStats {
    bool          enabled                    = false;
    bool          paging_active              = false;
    std::uint32_t logical_n_ctx              = 0u;
    std::uint32_t physical_gpu_cells         = 0u;
    std::uint32_t global_layers              = 0u;
    std::uint32_t page_tokens                = 64u;
    std::uint32_t hot_ram_ring_pages         = 0u;
    std::uint64_t hot_ram_direct_bytes       = 0u;
    std::uint32_t active_archived_pages      = 0u;
    std::uint32_t active_ssd_pages           = 0u;
    std::int32_t  max_logical_pos_seen       = -1;
    std::uint64_t pages_archived_total       = 0u;
    std::uint64_t pages_evicted_total        = 0u;
    std::uint64_t pages_swapped_in           = 0u;
    std::uint64_t ram_tier_hits              = 0u;
    std::uint64_t ssd_tier_writes            = 0u;
    std::uint64_t ssd_tier_reads             = 0u;
    std::uint64_t quest_queries              = 0u;
    std::uint64_t quest_total_us             = 0u;
    std::uint64_t async_io_jobs              = 0u;
    std::uint64_t async_io_wait_us           = 0u;
    std::uint32_t vault_indexed_pages        = 0u;
    std::uint32_t vault_checkpoints          = 0u;
    std::uint64_t vault_page_saves           = 0u;
    std::uint64_t vault_page_hits            = 0u;
    std::uint64_t vault_ckpt_saves           = 0u;
    std::uint64_t vault_ckpt_hits            = 0u;
    std::uint32_t vault_last_restored_tokens = 0u;
    std::uint64_t vault_last_restore_us      = 0u;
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
    static constexpr std::uint32_t kHeadHotRamPages     = 4096u;    // 262,144 tokens in Head Write-Back GDDR6 Direct RAM (~728 MiB, +16K GPU = 278.5K pure RAM!)
    static constexpr std::uint32_t kMaxVaultPages       = 32768u;   // 2,097,152 tokens (2M) persistent content-addressed NVMe page pool
    static constexpr std::uint32_t kVaultHashBuckets    = 65536u;   // O(1) open-addressing PageHash128 -> vault_slot table
    static constexpr std::uint32_t kMaxVaultCheckpoints = 32u;      // 32 Aged-LFU SWA + DFlash-2 + PageChain checkpoints

    // Fast cumulative 128-bit 64-token page hash chain (< 0.9 ms for 1,048,576 tokens):
    // `out_hashes[g]` uniquely commits to the exact token prefix `tokens[0 .. (g + 1) * 64 - 1]`.
    static void compute_page_hash_chain(
        const std::int32_t * tokens,
        std::size_t n_tokens,
        std::vector<PageHash128> & out_hashes)
    {
        const std::size_t n_pages = std::min<std::size_t>(n_tokens / kPageTokens, kMaxLogicalPages);
        out_hashes.resize(n_pages);
        if (!tokens || n_pages == 0u) {
            out_hashes.clear();
            return;
        }
        auto mix64 = [](std::uint64_t z) noexcept -> std::uint64_t {
            z ^= (z >> 30u);
            z *= 0xBF58476D1CE4E5B9ull;
            z ^= (z >> 27u);
            z *= 0x94D049BB133111EBull;
            z ^= (z >> 31u);
            return z;
        };
        std::uint64_t h0 = 0x6A09E667F3BCC908ull;
        std::uint64_t h1 = 0xBB67AE8584CAA73Bull;
        for (std::size_t g = 0u; g < n_pages; ++g) {
            const std::int32_t * p = tokens + g * kPageTokens;
            for (std::uint32_t t = 0u; t < kPageTokens; ++t) {
                const std::uint64_t v = static_cast<std::uint64_t>(static_cast<std::uint32_t>(p[t])) + 0x9E3779B97F4A7C15ull;
                h0 = (h0 ^ v) * 0x100000001B3ull;
                h1 = ((h1 << 13u) | (h1 >> 51u)) ^ (v * 0xC2B2AE3D27D4EB4Full);
            }
            h0 ^= static_cast<std::uint64_t>(g) * 0xD6E8FEB86659FD93ull;
            h1 ^= static_cast<std::uint64_t>(g + 1u) * 0xA5A3564E27F88659ull;
            std::uint64_t lo = mix64(h0 ^ (h1 >> 17u));
            std::uint64_t hi = mix64(h1 ^ (h0 >> 19u));
            if ((lo | hi) == 0ull) lo = 1ull;
            out_hashes[g] = PageHash128{ lo, hi };
        }
    }

    Glimmer1mTieredKvPager() {
        vault_hash_buckets_.fill(-1);
        reset_tables_unlocked();
    }

    ~Glimmer1mTieredKvPager() {
        stop_io_worker();
        std::lock_guard<std::mutex> lk(mtx_);
        close_vault_unlocked();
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
        stop_io_worker();
        std::lock_guard<std::mutex> lk(mtx_);
        close_vault_unlocked();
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
        index_page_bytes_   = std::size_t(n_layers_) * kIndexBytesPerLayer;
        role_tag_           = role_tag.empty() ? std::string("kv") : role_tag;

        ssd_dir_ = ssd_dir;
        if (!ssd_dir_.empty()) {
            ssd_path_         = ssd_dir_ + "/" + role_tag_ + "_kv_1m.bin";
            vault_prefix_     = ssd_dir_ + "/vault_1m_" + role_tag_;
            vault_idx_path_   = vault_prefix_ + ".idx";
            vault_pages_path_ = vault_prefix_ + "_pages.bin";
            vault_qidx_path_  = vault_prefix_ + "_qidx.bin";
            vault_enabled_    = enabled_;
        } else {
            ssd_path_.clear();
            vault_prefix_.clear();
            vault_idx_path_.clear();
            vault_pages_path_.clear();
            vault_qidx_path_.clear();
            vault_enabled_ = false;
        }

        hot_ram_storage_.release();
        io_free_bufs_.clear();
        active_prompt_hashes_.clear();
        for (auto & sl : index_slabs_) sl.reset();
        scratch_page_.clear();
        max_logical_pos_seen_       = -1;
        async_io_jobs_              = 0u;
        async_io_wait_us_           = 0u;
        vault_page_saves_           = 0u;
        vault_page_hits_            = 0u;
        vault_ckpt_saves_           = 0u;
        vault_ckpt_hits_            = 0u;
        vault_last_restored_tokens_ = 0u;
        vault_last_restore_us_      = 0u;
        reset_tables_unlocked();
        if (vault_enabled_) {
            load_vault_index_unlocked();
        }
        if (enabled_) {
            if (role_tag_ == "head" && hot_ram_cap_pages_ > kDefaultHotRamPages) {
                (void)ensure_hot_ram_allocated_unlocked();
            }
            io_stop_   = false;
            io_thread_ = std::thread([this]() { io_worker_loop(); });
        }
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
        std::unique_lock<std::mutex> lk(mtx_);
        wait_async_idle_unlocked(lk);
        active_prompt_hashes_.clear();
        reset_tables_unlocked();
#if !defined(_WIN32)
        if (ssd_fd_ >= 0) {
            (void)::ftruncate(ssd_fd_, 0);
        }
#endif
    }

    Glimmer1mTieredKvStats get_stats() const noexcept {
        std::unique_lock<std::mutex> lk(mtx_);
        const_cast<Glimmer1mTieredKvPager *>(this)->wait_async_idle_unlocked(lk);
        Glimmer1mTieredKvStats st{};
        st.enabled                    = enabled_;
        st.paging_active              = paging_active_.load(std::memory_order_relaxed);
        st.logical_n_ctx              = logical_n_ctx_;
        st.physical_gpu_cells         = physical_gpu_cells_;
        st.global_layers              = n_layers_;
        st.page_tokens                = kPageTokens;
        st.hot_ram_ring_pages         = enabled_ ? hot_ram_cap_pages_ : 0u;
        st.hot_ram_direct_bytes       = enabled_ ? hot_ram_storage_.direct_bytes() : 0u;
        st.active_archived_pages      = active_archived_pages_;
        st.active_ssd_pages           = active_ssd_pages_;
        st.max_logical_pos_seen       = max_logical_pos_seen_;
        st.pages_archived_total       = pages_archived_total_;
        st.pages_evicted_total        = pages_evicted_total_;
        st.pages_swapped_in           = pages_swapped_in_;
        st.ram_tier_hits              = ram_tier_hits_;
        st.ssd_tier_writes            = ssd_tier_writes_;
        st.ssd_tier_reads             = ssd_tier_reads_;
        st.quest_queries              = quest_queries_;
        st.quest_total_us             = quest_total_us_;
        st.async_io_jobs              = async_io_jobs_;
        st.async_io_wait_us           = async_io_wait_us_;
        st.vault_indexed_pages        = vault_live_pages_;
        st.vault_checkpoints          = vault_live_ckpts_;
        st.vault_page_saves           = vault_page_saves_;
        st.vault_page_hits            = vault_page_hits_;
        st.vault_ckpt_saves           = vault_ckpt_saves_;
        st.vault_ckpt_hits            = vault_ckpt_hits_;
        st.vault_last_restored_tokens = vault_last_restored_tokens_;
        st.vault_last_restore_us      = vault_last_restore_us_;
        return st;
    }

    // Bind cumulative 128-bit page hashes for the active prompt's full 64-token pages (`0 .. n_hashes - 1`)
    // so archived pages are automatically indexed into the Persistent 1M NVMe KV Vault in the background.
    void set_prompt_page_hashes(const PageHash128 * hashes, std::size_t n_hashes) {
        std::unique_lock<std::mutex> lk(mtx_);
        wait_async_idle_unlocked(lk);
        const std::size_t keep = (hashes != nullptr) ? std::min<std::size_t>(n_hashes, kMaxLogicalPages) : 0u;
        active_prompt_hashes_.assign(hashes, hashes + keep);
    }

    // Return all restorable persistent checkpoints `<= max_usable_pages` whose cumulative `tip_hash`
    // matches `active_prompt_hashes_[num_pages - 1]` and whose every historical page `0 .. num_pages - 1`
    // is verified present in the Vault, sorted descending by `num_pages` (longest prefix first!).
    void query_vault_restorable_checkpoints(
        std::uint32_t max_usable_pages,
        std::vector<std::uint32_t> & out_pages_desc) const
    {
        out_pages_desc.clear();
        std::unique_lock<std::mutex> lk(mtx_);
        const_cast<Glimmer1mTieredKvPager *>(this)->wait_async_idle_unlocked(lk);
        if (!enabled_ || !vault_enabled_ || active_prompt_hashes_.empty()) return;
        const std::uint32_t lim = std::min<std::uint32_t>(
            max_usable_pages,
            static_cast<std::uint32_t>(active_prompt_hashes_.size()));
        if (lim < 32u) return;

        for (std::uint32_t ci = 0u; ci < kMaxVaultCheckpoints; ++ci) {
            const auto & ck = vault_ckpts_[ci];
            if (!ck.valid || ck.num_pages < 32u || ck.num_pages > lim) continue;
            if (ck.tip_hash != active_prompt_hashes_[ck.num_pages - 1u]) continue;
            bool all_pages_live = true;
            for (std::uint32_t g = 0u; g < ck.num_pages; ++g) {
                if (find_vault_slot_by_hash_unlocked(active_prompt_hashes_[g]) < 0) {
                    all_pages_live = false;
                    break;
                }
            }
            if (all_pages_live) {
                out_pages_desc.push_back(ck.num_pages);
            }
        }
        std::sort(out_pages_desc.begin(), out_pages_desc.end(), std::greater<std::uint32_t>());
        out_pages_desc.erase(std::unique(out_pages_desc.begin(), out_pages_desc.end()), out_pages_desc.end());
    }

    // Persist an exact 64-token-aligned checkpoint at `ckpt_pages` (`token_count = ckpt_pages * 64`):
    // - When `async_write == false` (default): flushes completed GPU frames, waits for background indexing,
    //   captures the 39-layer SWA-2048 ring (+ optional Tail DFlash-2 KV snapshot `aux_data`), and writes synchronously.
    // - When `async_write == true` (Item 1A non-blocking Prefill path): snapshots SWA + aux in RAM and queues
    //   `AsyncJobKind::SaveCheckpoint` behind all FIFO `IndexAndVault` page jobs on `io_thread_` so NVMe writes
    //   overlap 100% with Head & Tail GPU Prefill!
    bool save_vault_checkpoint(
        void * backend_ctx,
        std::uint32_t ckpt_pages,
        const void * aux_data = nullptr,
        std::size_t aux_bytes = 0u,
        bool async_write = false)
    {
        if (!enabled_ || !vault_enabled_ || !backend_ctx || ckpt_pages < 32u || ckpt_pages > kMaxLogicalPages) {
            return false;
        }
        std::unique_lock<std::mutex> lk(mtx_);
        if (ckpt_pages > active_prompt_hashes_.size()) {
            return false;
        }
        std::array<std::int32_t, kPhysicalFrames> pos0{};
        std::array<std::uint8_t, kPhysicalFrames> cnt{};
        if (ops_.scan_frames(backend_ctx, pos0.data(), cnt.data()) < 0) {
            return false;
        }
        if (!archive_completed_from_scan_unlocked(backend_ctx, pos0, cnt, &lk)) {
            return false;
        }

        if (async_write && io_thread_.joinable()) {
            for (std::uint32_t g = 0u; g < ckpt_pages; ++g) {
                if (!active_prompt_hashes_[g].valid() || !page_archived_[g]) {
                    return false;
                }
            }
            std::vector<std::uint8_t> swa_buf;
            if (ops_.get_swa_size != nullptr && ops_.read_swa_state != nullptr) {
                const std::size_t swa_sz = ops_.get_swa_size(backend_ctx);
                if (swa_sz == 0u || swa_sz > (96ull << 20)) {
                    return false;
                }
                swa_buf.resize(swa_sz);
                const std::size_t got_swa = ops_.read_swa_state(backend_ctx, swa_buf.data(), swa_sz);
                if (got_swa != swa_sz) {
                    return false;
                }
            }
            AsyncIoJob cjob{};
            cjob.kind       = AsyncJobKind::SaveCheckpoint;
            cjob.gen        = io_gen_;
            cjob.ckpt_pages = ckpt_pages;
            cjob.ckpt_hashes.assign(
                active_prompt_hashes_.begin(),
                active_prompt_hashes_.begin() + static_cast<std::ptrdiff_t>(ckpt_pages));
            cjob.data = std::move(swa_buf);
            if (aux_data != nullptr && aux_bytes > 0u) {
                const auto * ap = static_cast<const std::uint8_t *>(aux_data);
                cjob.ckpt_aux.assign(ap, ap + aux_bytes);
            }
            ++async_io_jobs_;
            io_queue_.push_back(std::move(cjob));
            io_cv_.notify_one();
            return true;
        }

        wait_async_idle_unlocked(lk);

        // Verify every page `0 .. ckpt_pages - 1` is persisted in the Vault and bump its Aged-LFU protection.
        const std::uint64_t tick = ++vault_lru_tick_;
        for (std::uint32_t g = 0u; g < ckpt_pages; ++g) {
            const PageHash128 & ph = active_prompt_hashes_[g];
            if (!ph.valid()) return false;
            std::int32_t vs = page_vault_slot_[g];
            if (vs < 0 || static_cast<std::uint32_t>(vs) >= vault_entries_.size() ||
                !vault_entries_[static_cast<std::size_t>(vs)].valid() ||
                vault_entries_[static_cast<std::size_t>(vs)].hash() != ph) {
                vs = find_vault_slot_by_hash_unlocked(ph);
                if (vs < 0) {
                    const std::uint8_t * pbytes = fetch_archived_page_bytes_unlocked(g);
                    const std::uint16_t * qbox  = get_index_box_ptr_unlocked(g, 0u);
                    if (!pbytes || !qbox) return false;
                    vs = store_page_into_vault_sync_unlocked(ph, pbytes, qbox);
                    if (vs < 0) return false;
                }
                page_vault_slot_[g] = vs;
            }
            touch_vault_entry_unlocked(static_cast<std::uint32_t>(vs), tick);
        }

        std::vector<std::uint8_t> swa_buf;
        if (ops_.get_swa_size != nullptr && ops_.read_swa_state != nullptr) {
            const std::size_t swa_sz = ops_.get_swa_size(backend_ctx);
            if (swa_sz == 0u || swa_sz > (96ull << 20)) {
                return false;
            }
            swa_buf.resize(swa_sz);
            const std::size_t got_swa = ops_.read_swa_state(backend_ctx, swa_buf.data(), swa_sz);
            if (got_swa != swa_sz) {
                return false;
            }
        }

        const PageHash128 tip_hash = active_prompt_hashes_[ckpt_pages - 1u];
        int ck_idx = -1;
        for (std::uint32_t ci = 0u; ci < kMaxVaultCheckpoints; ++ci) {
            if (vault_ckpts_[ci].valid &&
                vault_ckpts_[ci].num_pages == ckpt_pages &&
                vault_ckpts_[ci].tip_hash == tip_hash) {
                ck_idx = static_cast<int>(ci);
                break;
            }
        }
        if (ck_idx < 0) {
            for (std::uint32_t ci = 0u; ci < kMaxVaultCheckpoints; ++ci) {
                if (!vault_ckpts_[ci].valid) {
                    ck_idx = static_cast<int>(ci);
                    break;
                }
            }
        }
        if (ck_idx < 0) {
            ck_idx = 0;
            for (std::uint32_t ci = 1u; ci < kMaxVaultCheckpoints; ++ci) {
                if (vault_ckpts_[ci].use_count < vault_ckpts_[static_cast<std::size_t>(ck_idx)].use_count ||
                    (vault_ckpts_[ci].use_count == vault_ckpts_[static_cast<std::size_t>(ck_idx)].use_count &&
                     vault_ckpts_[ci].last_used < vault_ckpts_[static_cast<std::size_t>(ck_idx)].last_used)) {
                    ck_idx = static_cast<int>(ci);
                }
            }
        }

        VaultCkptFileHeader chdr{};
        std::memcpy(chdr.magic, "MG1MVCK1", 8u);
        chdr.version     = 1u;
        chdr.n_layers    = n_layers_;
        chdr.k_row_bytes = k_row_bytes_;
        chdr.v_row_bytes = v_row_bytes_;
        chdr.num_pages   = ckpt_pages;
        chdr.tip_hash    = tip_hash;
        chdr.swa_bytes   = swa_buf.size();
        chdr.aux_bytes   = (aux_data != nullptr) ? aux_bytes : 0u;
        chdr.checksum    = compute_vault_ckpt_checksum(
            active_prompt_hashes_.data(), ckpt_pages,
            swa_buf.empty() ? nullptr : swa_buf.data(), swa_buf.size(),
            static_cast<const std::uint8_t *>(aux_data), static_cast<std::size_t>(chdr.aux_bytes));

        const std::string cpath = vault_ckpt_path_unlocked(static_cast<std::uint32_t>(ck_idx));
        if (!write_atomic_4part_0777(
                cpath,
                &chdr, sizeof(chdr),
                active_prompt_hashes_.data(), std::size_t(ckpt_pages) * sizeof(PageHash128),
                swa_buf.empty() ? nullptr : swa_buf.data(), swa_buf.size(),
                aux_data, static_cast<std::size_t>(chdr.aux_bytes))) {
            return false;
        }

        auto & cs = vault_ckpts_[static_cast<std::size_t>(ck_idx)];
        const bool was_valid = cs.valid;
        const bool same_key  = was_valid && (cs.num_pages == ckpt_pages) && (cs.tip_hash == tip_hash);
        cs.valid     = true;
        cs.num_pages = ckpt_pages;
        cs.use_count = same_key ? std::min<std::uint32_t>(65535u, cs.use_count + 1u) : 1u;
        cs.tip_hash  = tip_hash;
        cs.last_used = tick;
        cs.swa_bytes = chdr.swa_bytes;
        cs.aux_bytes = chdr.aux_bytes;
        cs.checksum  = chdr.checksum;
        if (!was_valid) ++vault_live_ckpts_;
        ++vault_ckpt_saves_;
        vault_idx_dirty_ = true;
        (void)flush_vault_index_unlocked();
        return true;
    }

    // Plan B2: ~1 s On-Demand Lazy Restore from Persistent 1M NVMe KV Vault!
    // Loads ONLY the compact Quest FP16 `(min_K, max_K)` bounding boxes (`~4 MiB` at 37K, `112 MiB` at 1M) +
    // SWA-2048 ring (`~22 MiB` Head / `~17 MiB` Tail) + `<= 240` pinned/landmark Global GPU frames (`~44 MiB`),
    // leaving gigabytes of historical KV pages on NVMe SSD for Quest Top-K on-demand `pread`!
    bool restore_vault_checkpoint(
        void * backend_ctx,
        std::uint32_t target_pages,
        std::vector<std::uint8_t> * out_aux = nullptr)
    {
        if (out_aux) out_aux->clear();
        if (!enabled_ || !vault_enabled_ || !backend_ctx || target_pages < 32u || target_pages > kMaxLogicalPages) {
            return false;
        }
        const auto t_r0 = clock_us();
        std::unique_lock<std::mutex> lk(mtx_);
        wait_async_idle_unlocked(lk);
        if (target_pages > active_prompt_hashes_.size()) {
            return false;
        }
        if (!ensure_vault_data_files_open_unlocked()) {
            return false;
        }

        const PageHash128 want_tip = active_prompt_hashes_[target_pages - 1u];
        int ck_idx = -1;
        for (std::uint32_t ci = 0u; ci < kMaxVaultCheckpoints; ++ci) {
            if (vault_ckpts_[ci].valid &&
                vault_ckpts_[ci].num_pages == target_pages &&
                vault_ckpts_[ci].tip_hash == want_tip) {
                ck_idx = static_cast<int>(ci);
                break;
            }
        }
        if (ck_idx < 0) return false;

        const std::string cpath = vault_ckpt_path_unlocked(static_cast<std::uint32_t>(ck_idx));
        VaultCkptFileHeader chdr{};
        std::vector<PageHash128> ck_hashes(target_pages);
        std::vector<std::uint8_t> swa_buf;
        std::vector<std::uint8_t> aux_buf;
        if (!read_vault_ckpt_file_unlocked(cpath, target_pages, chdr, ck_hashes, swa_buf, aux_buf)) {
            vault_ckpts_[static_cast<std::size_t>(ck_idx)].valid = false;
            if (vault_live_ckpts_ > 0u) --vault_live_ckpts_;
            vault_idx_dirty_ = true;
            return false;
        }

        std::vector<std::int32_t> vslots(target_pages, -1);
        for (std::uint32_t g = 0u; g < target_pages; ++g) {
            if (ck_hashes[g] != active_prompt_hashes_[g]) return false;
            const std::int32_t vs = find_vault_slot_by_hash_unlocked(ck_hashes[g]);
            if (vs < 0) return false;
            vslots[g] = vs;
        }

        // Restore SWA-2048 ring first (before populating `kv_base` frames, since `write_swa_state` trims ` >= trim_pos`).
        if (ops_.write_swa_state != nullptr) {
            if (swa_buf.empty() ||
                !ops_.write_swa_state(
                    backend_ctx,
                    swa_buf.data(),
                    swa_buf.size(),
                    static_cast<std::int32_t>(target_pages * kPageTokens))) {
                return false;
            }
        }

        reset_tables_unlocked();
        if (!ensure_hot_ram_allocated_unlocked()) {
            return false;
        }

        // Lazy-load ONLY the compact Quest FP16 `(min_K, max_K)` index boxes (`7 KiB/page` Head, `6 KiB/page` Tail)
        // and link every logical page `0 .. target_pages - 1` directly to its persistent `vslots[g]` in `vault_pages.bin`!
        const std::uint64_t tick = ++vault_lru_tick_;
        for (std::uint32_t g = 0u; g < target_pages; ++g) {
            std::uint16_t * box_dst = ensure_index_box_ptr_unlocked(g, 0u);
            if (!box_dst) {
                reset_tables_unlocked();
                return false;
            }
            const auto vs = static_cast<std::uint32_t>(vslots[g]);
            if (!pread_exact_fd(
                    vault_qidx_fd_,
                    box_dst,
                    index_page_bytes_,
                    static_cast<std::uint64_t>(vs) * index_page_bytes_)) {
                reset_tables_unlocked();
                return false;
            }
            page_archived_[g]   = true;
            page_on_ssd_[g]     = true;
            page_vault_slot_[g] = vslots[g];
            ++active_archived_pages_;
            ++active_ssd_pages_;
            touch_vault_entry_unlocked(vs, tick);
        }

        // Populate `<= 240` physical GPU `kv_base` frames so `[0..239]` is 100% hole-free and ready for the query chunk!
        if (target_pages <= kResidentPoolFrames) {
            for (std::uint32_t g = 0u; g < target_pages; ++g) {
                if (!swap_archived_page_into_frame_unlocked(backend_ctx, g, g)) {
                    reset_tables_unlocked();
                    return false;
                }
            }
            for (std::uint32_t f = target_pages; f < kPhysicalFrames; ++f) {
                (void)ops_.evict_frame(backend_ctx, f, f == target_pages);
            }
            paging_active_.store(false, std::memory_order_relaxed);
        } else {
            // Frames 0..3: Sink [0..3]
            for (std::uint32_t g = 0u; g < kSinkPinnedPages; ++g) {
                if (!swap_archived_page_into_frame_unlocked(backend_ctx, g, g)) {
                    reset_tables_unlocked();
                    return false;
                }
            }
            // Frames 176..239: Recent 64 pinned pages `[target_pages - 64 .. target_pages - 1]`
            const std::uint32_t recent_base = target_pages - kRecentPinnedPages;
            const std::uint32_t recent_frame0 = kResidentPoolFrames - kRecentPinnedPages;
            for (std::uint32_t r = 0u; r < kRecentPinnedPages; ++r) {
                if (!swap_archived_page_into_frame_unlocked(backend_ctx, recent_base + r, recent_frame0 + r)) {
                    reset_tables_unlocked();
                    return false;
                }
            }
            // Frames 4..175: 172 evenly strided historical pages across `[4 .. recent_base)`
            const std::uint32_t mid_span = recent_base - kSinkPinnedPages;
            for (std::uint32_t k = 0u; k < kQuestRetrievedPages; ++k) {
                const std::uint32_t g = kSinkPinnedPages +
                    static_cast<std::uint32_t>((std::uint64_t(k) * mid_span) / kQuestRetrievedPages);
                const std::uint32_t dst_f = kSinkPinnedPages + k;
                if (!swap_archived_page_into_frame_unlocked(backend_ctx, g, dst_f)) {
                    reset_tables_unlocked();
                    return false;
                }
            }
            // Clear Frontier `[240..255]` and set `v_heads[0]` to `240 * 64`!
            for (std::uint32_t f = kFrontierBaseFrame; f < kPhysicalFrames; ++f) {
                (void)ops_.evict_frame(backend_ctx, f, /*set_head_to_frame=*/false);
            }
            (void)ops_.evict_frame(backend_ctx, kFrontierBaseFrame, /*set_head_to_frame=*/true);
            paging_active_.store(true, std::memory_order_relaxed);
        }

        max_logical_pos_seen_ = static_cast<std::int32_t>(target_pages * kPageTokens) - 1;
        auto & cs = vault_ckpts_[static_cast<std::size_t>(ck_idx)];
        cs.last_used = tick;
        if (cs.use_count < 65535u) ++cs.use_count;
        vault_page_hits_            += target_pages;
        ++vault_ckpt_hits_;
        vault_last_restored_tokens_  = target_pages * kPageTokens;
        vault_last_restore_us_       = clock_us() - t_r0;
        if (out_aux) *out_aux = std::move(aux_buf);
        return true;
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

        std::unique_lock<std::mutex> lk(mtx_);
        if (end_pos - 1 > max_logical_pos_seen_) {
            max_logical_pos_seen_ = end_pos - 1;
        }
        return sync_and_make_frontier_room_unlocked(backend_ctx, batch_pos0, batch_count, &lk);
    }

    // Synchronize pager metadata after `llama_memory_seq_rm(mem, 0, new_len, -1)`:
    // invalidates archived pages `>= floor(new_len / 64)` (if incomplete) and heals any freed/partial slots in 0..239.
    bool trim_from_pos(void * backend_ctx, std::int32_t new_len) {
        if (!enabled_ || !backend_ctx) return true;
        if (new_len <= 0) {
            reset();
            return true;
        }
        std::unique_lock<std::mutex> lk(mtx_);
        wait_async_idle_unlocked(lk);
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

        std::unique_lock<std::mutex> lk(mtx_);
        if (paging_active_.load(std::memory_order_relaxed) ||
            query_pos_limit >= static_cast<std::int32_t>(kResidentPoolFrames * kPageTokens)) {
            if (!sync_and_make_frontier_room_unlocked(backend_ctx, query_pos_limit, kPageTokens, &lk)) {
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
        wait_async_idle_unlocked(lk);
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
        std::unique_lock<std::mutex> lk(mtx_);
        if (paging_active_.load(std::memory_order_relaxed) ||
            query_pos_limit >= static_cast<std::int32_t>(kResidentPoolFrames * kPageTokens)) {
            if (!sync_and_make_frontier_room_unlocked(backend_ctx, query_pos_limit, kPageTokens, &lk)) {
                return 0u;
            }
        }
        std::array<std::int32_t, kPhysicalFrames> pos0{};
        std::array<std::uint8_t, kPhysicalFrames> cnt{};
        if (ops_.scan_frames(backend_ctx, pos0.data(), cnt.data()) < 0) return 0u;
        if (!archive_completed_from_scan_unlocked(backend_ctx, pos0, cnt)) return 0u;
        wait_async_idle_unlocked(lk);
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
        std::unique_lock<std::mutex> lk(mtx_);
        const_cast<Glimmer1mTieredKvPager *>(this)->wait_async_idle_unlocked(lk);
        return page_id < kMaxLogicalPages && page_on_ssd_[page_id];
    }

    bool is_page_in_vault(std::uint32_t page_id) const noexcept {
        std::unique_lock<std::mutex> lk(mtx_);
        const_cast<Glimmer1mTieredKvPager *>(this)->wait_async_idle_unlocked(lk);
        return page_id < kMaxLogicalPages && page_vault_slot_[page_id] >= 0;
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
    std::size_t        index_page_bytes_   = 0u;
    std::string        role_tag_;
    std::string        ssd_dir_;
    std::string        ssd_path_;
    int                ssd_fd_             = -1;
    Glimmer1mKvBackendOps ops_{};

    // Per-page & per-frame state tables (fixed lightweight footprint: ~210 KiB total for 1M tokens!)
    std::array<bool, kMaxLogicalPages>          page_archived_{};
    std::array<bool, kMaxLogicalPages>          page_on_ssd_{};
    std::array<bool, kMaxLogicalPages>          page_async_pending_{};
    std::array<std::int16_t, kMaxLogicalPages>  page_to_ram_slot_{};
    std::array<std::int16_t, kMaxLogicalPages>  page_to_frame_{};
    std::array<std::int32_t, kMaxLogicalPages>  page_vault_slot_{};
    std::array<std::int32_t, kPhysicalFrames>   frame_to_page_{};
    std::array<std::uint64_t, kPhysicalFrames>  frame_last_touch_{};
    std::array<std::uint32_t, kPhysicalFrames>  frame_quest_epoch_{};
    std::array<float, kPhysicalFrames>          frame_quest_score_{};

    // Tier 1: Lazy Hot RAM Ring (`hot_ram_cap_pages_ * page_bytes_`) backed by Write-Back GDDR6 Direct Memory on PS5
    struct HotRamDirectArena {
        std::uint8_t *            direct_ptr         = nullptr;
        std::int64_t              direct_phys        = -1;
        std::size_t               direct_alloc_bytes = 0u;
        std::size_t               logical_bytes      = 0u;
        std::vector<std::uint8_t> heap_fallback;

        HotRamDirectArena() = default;
        ~HotRamDirectArena() { release(); }
        HotRamDirectArena(const HotRamDirectArena &) = delete;
        HotRamDirectArena & operator=(const HotRamDirectArena &) = delete;

        std::uint8_t * data() noexcept {
            return direct_ptr ? direct_ptr : (heap_fallback.empty() ? nullptr : heap_fallback.data());
        }
        const std::uint8_t * data() const noexcept {
            return direct_ptr ? direct_ptr : (heap_fallback.empty() ? nullptr : heap_fallback.data());
        }
        std::size_t size() const noexcept { return logical_bytes; }
        std::uint64_t direct_bytes() const noexcept { return static_cast<std::uint64_t>(direct_alloc_bytes); }

        void release() noexcept {
#if GLIMMER15_KV1M_HAS_PS5_DIRECT_MEM
            if (direct_ptr && direct_alloc_bytes > 0u) {
                (void)sceKernelMunmap(direct_ptr, direct_alloc_bytes);
            }
            if (direct_phys >= 0 && direct_alloc_bytes > 0u) {
                (void)sceKernelReleaseDirectMemory(direct_phys, direct_alloc_bytes);
            }
#endif
            direct_ptr         = nullptr;
            direct_phys        = -1;
            direct_alloc_bytes = 0u;
            logical_bytes      = 0u;
            heap_fallback.clear();
            heap_fallback.shrink_to_fit();
        }
    };

    HotRamDirectArena                           hot_ram_storage_;
    std::vector<std::int32_t>                   ram_slot_to_page_;
    std::uint32_t                               ram_ring_hand_ = 0u;
    std::vector<std::uint8_t>                   scratch_page_;

    // Quest FP16 `(min_K, max_K)` slabs (`16` lazy slabs x `1,024` pages x `n_layers_` x `1,024 B`)
    std::array<std::unique_ptr<std::uint16_t[]>, kMaxIndexSlabs> index_slabs_{};

    // Plan A3 + Item 1A: Asynchronous Background Quest-Index + NVMe SSD / Persistent Vault & Checkpoint Writer
    enum class AsyncJobKind : std::uint8_t {
        IndexAndVault  = 0,
        SpillSsd       = 1,
        SaveCheckpoint = 2,
    };
    struct AsyncIoJob {
        AsyncJobKind              kind       = AsyncJobKind::IndexAndVault;
        std::uint32_t             gen        = 0u;
        std::uint32_t             page_id    = 0u;
        std::uint32_t             ckpt_pages = 0u;
        PageHash128               hash{};
        std::vector<std::uint8_t> data;
        std::vector<PageHash128>  ckpt_hashes;
        std::vector<std::uint8_t> ckpt_aux;
    };
    std::thread                            io_thread_;
    mutable std::condition_variable        io_cv_;
    mutable std::condition_variable        io_done_cv_;
    std::deque<AsyncIoJob>                 io_queue_;
    std::vector<std::vector<std::uint8_t>> io_free_bufs_;
    bool                                   io_inflight_ = false;
    bool                                   io_stop_     = false;
    std::uint32_t                          io_gen_      = 1u;

    // Plan B1-B3: Content-Addressable Persistent 1M NVMe KV Vault
    #pragma pack(push, 1)
    struct VaultPageEntry {
        std::uint64_t lo        = 0ull;
        std::uint64_t hi        = 0ull;
        std::uint64_t last_used = 0ull;
        std::uint32_t use_count = 0u;
        std::uint32_t flags     = 0u; // bit 0: valid

        bool valid() const noexcept { return (flags & 1u) != 0u; }
        PageHash128 hash() const noexcept { return PageHash128{ lo, hi }; }
    };
    static_assert(sizeof(VaultPageEntry) == 32u, "VaultPageEntry must be 32 bytes");

    struct VaultCkptSummary {
        bool          valid     = false;
        std::uint8_t  pad[3]{};
        std::uint32_t num_pages = 0u;
        std::uint32_t use_count = 0u;
        std::uint32_t reserved  = 0u;
        PageHash128   tip_hash{};
        std::uint64_t last_used = 0ull;
        std::uint64_t swa_bytes = 0ull;
        std::uint64_t aux_bytes = 0ull;
        std::uint64_t checksum  = 0ull;
    };
    static_assert(sizeof(VaultCkptSummary) == 64u, "VaultCkptSummary must be 64 bytes");

    struct VaultIndexFileHeader {
        char          magic[8]; // "MG1MVID1"
        std::uint32_t version;
        std::uint32_t n_layers;
        std::uint32_t k_row_bytes;
        std::uint32_t v_row_bytes;
        std::uint32_t high_water_slots;
        std::uint32_t num_ckpt_slots;
        std::uint64_t lru_tick;
        std::uint64_t checksum;
    };
    static_assert(sizeof(VaultIndexFileHeader) == 48u, "VaultIndexFileHeader must be 48 bytes");

    struct VaultCkptFileHeader {
        char          magic[8]; // "MG1MVCK1"
        std::uint32_t version;
        std::uint32_t n_layers;
        std::uint32_t k_row_bytes;
        std::uint32_t v_row_bytes;
        std::uint32_t num_pages;
        std::uint32_t reserved;
        PageHash128   tip_hash;
        std::uint64_t swa_bytes;
        std::uint64_t aux_bytes;
        std::uint64_t checksum;
    };
    static_assert(sizeof(VaultCkptFileHeader) == 72u, "VaultCkptFileHeader must be 72 bytes");
    #pragma pack(pop)

    bool                                               vault_enabled_          = false;
    bool                                               vault_idx_dirty_        = false;
    std::string                                        vault_prefix_;
    std::string                                        vault_idx_path_;
    std::string                                        vault_pages_path_;
    std::string                                        vault_qidx_path_;
    int                                                vault_pages_fd_         = -1;
    int                                                vault_qidx_fd_          = -1;
    std::vector<PageHash128>                           active_prompt_hashes_;
    std::vector<VaultPageEntry>                        vault_entries_;
    std::array<std::int32_t, kVaultHashBuckets>        vault_hash_buckets_{};
    std::array<VaultCkptSummary, kMaxVaultCheckpoints> vault_ckpts_{};
    std::uint32_t                                      vault_live_pages_       = 0u;
    std::uint32_t                                      vault_live_ckpts_       = 0u;
    std::uint64_t                                      vault_lru_tick_         = 0u;
    std::uint64_t                                      vault_age_tick_         = 0u;

    // Telemetry & epoch counters
    std::uint64_t touch_tick_                  = 0u;
    std::uint32_t quest_epoch_                 = 0u;
    std::uint32_t active_archived_pages_       = 0u;
    std::uint32_t active_ssd_pages_            = 0u;
    std::int32_t  max_logical_pos_seen_        = -1;
    std::uint64_t pages_archived_total_        = 0u;
    std::uint64_t pages_evicted_total_         = 0u;
    std::uint64_t pages_swapped_in_            = 0u;
    std::uint64_t ram_tier_hits_               = 0u;
    std::uint64_t ssd_tier_writes_             = 0u;
    std::uint64_t ssd_tier_reads_              = 0u;
    std::uint64_t quest_queries_               = 0u;
    std::uint64_t quest_total_us_              = 0u;
    std::uint64_t async_io_jobs_               = 0u;
    std::uint64_t async_io_wait_us_            = 0u;
    std::uint64_t vault_page_saves_            = 0u;
    std::uint64_t vault_page_hits_             = 0u;
    std::uint64_t vault_ckpt_saves_            = 0u;
    std::uint64_t vault_ckpt_hits_             = 0u;
    std::uint32_t vault_last_restored_tokens_  = 0u;
    std::uint64_t vault_last_restore_us_       = 0u;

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

    void stop_io_worker() noexcept {
        std::thread th_to_join;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (!io_thread_.joinable()) return;
            io_stop_ = true;
            io_cv_.notify_all();
            th_to_join = std::move(io_thread_);
        }
        if (th_to_join.joinable()) {
            th_to_join.join();
        }
        std::lock_guard<std::mutex> lk(mtx_);
        io_stop_ = false;
    }

    void wait_async_idle_unlocked(std::unique_lock<std::mutex> & lk) noexcept {
        if (io_queue_.empty() && !io_inflight_) return;
        const auto t_w0 = clock_us();
        io_done_cv_.wait(lk, [&]() { return io_queue_.empty() && !io_inflight_; });
        async_io_wait_us_ += (clock_us() - t_w0);
    }

    std::vector<std::uint8_t> acquire_io_buf_unlocked() {
        if (!io_free_bufs_.empty()) {
            auto b = std::move(io_free_bufs_.back());
            io_free_bufs_.pop_back();
            if (b.size() != page_bytes_) b.resize(page_bytes_);
            return b;
        }
        return std::vector<std::uint8_t>(page_bytes_);
    }

    void release_io_buf_unlocked(std::vector<std::uint8_t> && b) noexcept {
        if (io_free_bufs_.size() < 24u && b.capacity() == page_bytes_) {
            io_free_bufs_.push_back(std::move(b));
        }
    }

    static bool pwrite_exact_fd(int fd, const void * src, std::size_t nbytes, std::uint64_t offset) noexcept {
#if !defined(_WIN32)
        if (fd < 0 || (!src && nbytes > 0u)) return false;
        const auto * p = static_cast<const std::uint8_t *>(src);
        std::size_t done = 0u;
        while (done < nbytes) {
            const std::size_t chunk = std::min<std::size_t>(nbytes - done, 16u << 20);
            const ssize_t w = ::pwrite(fd, p + done, chunk, static_cast<off_t>(offset + done));
            if (w <= 0) {
                if (w < 0 && errno == EINTR) continue;
                return false;
            }
            done += static_cast<std::size_t>(w);
        }
        return true;
#else
        (void)fd; (void)src; (void)nbytes; (void)offset;
        return false;
#endif
    }

    static bool pread_exact_fd(int fd, void * dst, std::size_t nbytes, std::uint64_t offset) noexcept {
#if !defined(_WIN32)
        if (fd < 0 || (!dst && nbytes > 0u)) return false;
        auto * p = static_cast<std::uint8_t *>(dst);
        std::size_t done = 0u;
        while (done < nbytes) {
            const std::size_t chunk = std::min<std::size_t>(nbytes - done, 16u << 20);
            const ssize_t r = ::pread(fd, p + done, chunk, static_cast<off_t>(offset + done));
            if (r <= 0) {
                if (r < 0 && errno == EINTR) continue;
                return false;
            }
            done += static_cast<std::size_t>(r);
        }
        return true;
#else
        (void)fd; (void)dst; (void)nbytes; (void)offset;
        return false;
#endif
    }

    // Open a persistent Vault data file for O_RDWR inside a 0777 directory even if `glimmer15_mgr --normalize-perms`
    // chowned an earlier boot's file to root:0644 (atomically adopts ownership without losing a single byte!).
    static int open_rw_adopt_0777(const std::string & path) noexcept {
#if !defined(_WIN32)
        if (path.empty()) return -1;
        int fd = ::open(path.c_str(), O_RDWR | O_CREAT, 0666);
        if (fd >= 0) return fd;
        if (errno != EACCES && errno != EPERM) return -1;

        const int rfd = ::open(path.c_str(), O_RDONLY, 0);
        if (rfd < 0) return -1;
        const std::string tmp = path + ".adopt.tmp";
        (void)::unlink(tmp.c_str());
        const int wfd = ::open(tmp.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0666);
        if (wfd < 0) {
            ::close(rfd);
            return -1;
        }
        std::vector<std::uint8_t> buf(4u << 20);
        bool copy_ok = true;
        std::uint64_t off = 0ull;
        for (;;) {
            const ssize_t r = ::read(rfd, buf.data(), buf.size());
            if (r < 0) {
                if (errno == EINTR) continue;
                copy_ok = false;
                break;
            }
            if (r == 0) break;
            if (!pwrite_exact_fd(wfd, buf.data(), static_cast<std::size_t>(r), off)) {
                copy_ok = false;
                break;
            }
            off += static_cast<std::uint64_t>(r);
        }
        ::close(rfd);
        if (!copy_ok) {
            ::close(wfd);
            (void)::unlink(tmp.c_str());
            return -1;
        }
        (void)::unlink(path.c_str());
        if (::rename(tmp.c_str(), path.c_str()) != 0) {
            ::close(wfd);
            (void)::unlink(tmp.c_str());
            return -1;
        }
        return wfd;
#else
        (void)path;
        return -1;
#endif
    }

    static bool write_atomic_4part_0777(
        const std::string & path,
        const void * p0, std::size_t n0,
        const void * p1, std::size_t n1,
        const void * p2, std::size_t n2,
        const void * p3, std::size_t n3) noexcept
    {
#if !defined(_WIN32)
        if (path.empty()) return false;
        const std::string tmp = path + ".tmp";
        (void)::unlink(tmp.c_str());
        const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0666);
        if (fd < 0) return false;
        std::uint64_t off = 0ull;
        bool ok = true;
        if (n0 > 0u) { ok = ok && pwrite_exact_fd(fd, p0, n0, off); off += n0; }
        if (n1 > 0u) { ok = ok && pwrite_exact_fd(fd, p1, n1, off); off += n1; }
        if (n2 > 0u) { ok = ok && pwrite_exact_fd(fd, p2, n2, off); off += n2; }
        if (n3 > 0u) { ok = ok && pwrite_exact_fd(fd, p3, n3, off); off += n3; }
        ::close(fd);
        if (!ok) {
            (void)::unlink(tmp.c_str());
            return false;
        }
        (void)::unlink(path.c_str());
        if (::rename(tmp.c_str(), path.c_str()) != 0) {
            (void)::unlink(tmp.c_str());
            return false;
        }
        return true;
#else
        (void)path; (void)p0; (void)n0; (void)p1; (void)n1; (void)p2; (void)n2; (void)p3; (void)n3;
        return false;
#endif
    }

    std::string vault_ckpt_path_unlocked(std::uint32_t ck_idx) const {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "_ckpt_%02u.bin", ck_idx);
        return vault_prefix_ + buf;
    }

    static std::uint64_t compute_vault_idx_checksum(
        const VaultPageEntry * entries,
        std::uint32_t n_entries,
        const VaultCkptSummary * ckpts,
        std::uint32_t n_ckpts) noexcept
    {
        std::uint64_t h = 0xCBF29CE484222325ull ^ (std::uint64_t(n_entries) << 16u) ^ n_ckpts;
        for (std::uint32_t i = 0u; i < n_entries; ++i) {
            h ^= entries[i].lo ^ (entries[i].hi * 0x9E3779B97F4A7C15ull) ^ entries[i].flags;
            h *= 0x100000001B3ull;
        }
        for (std::uint32_t c = 0u; c < n_ckpts; ++c) {
            if (!ckpts[c].valid) continue;
            h ^= ckpts[c].tip_hash.lo ^ ckpts[c].tip_hash.hi ^ ckpts[c].num_pages ^ ckpts[c].checksum;
            h *= 0x100000001B3ull;
        }
        return h;
    }

    static std::uint64_t compute_vault_ckpt_checksum(
        const PageHash128 * hashes,
        std::uint32_t n_pages,
        const std::uint8_t * swa_p,
        std::size_t swa_n,
        const std::uint8_t * aux_p,
        std::size_t aux_n) noexcept
    {
        std::uint64_t h = 0xCBF29CE484222325ull ^ n_pages ^ (swa_n << 8u) ^ (aux_n << 24u);
        if (hashes && n_pages > 0u) {
            for (std::uint32_t i = 0u; i < n_pages; ++i) {
                h ^= hashes[i].lo ^ (hashes[i].hi * 0x9E3779B97F4A7C15ull);
                h *= 0x100000001B3ull;
            }
        }
        if (swa_p && swa_n > 0u) {
            const std::size_t step = std::max<std::size_t>(1u, swa_n / 4096u);
            for (std::size_t i = 0u; i < swa_n; i += step) {
                h ^= swa_p[i];
                h *= 0x100000001B3ull;
            }
            h ^= swa_p[swa_n - 1u];
            h *= 0x100000001B3ull;
        }
        if (aux_p && aux_n > 0u) {
            const std::size_t step = std::max<std::size_t>(1u, aux_n / 1024u);
            for (std::size_t i = 0u; i < aux_n; i += step) {
                h ^= aux_p[i];
                h *= 0x100000001B3ull;
            }
            h ^= aux_p[aux_n - 1u];
            h *= 0x100000001B3ull;
        }
        return h;
    }

    void rebuild_vault_hash_table_unlocked() noexcept {
        vault_hash_buckets_.fill(-1);
        vault_live_pages_ = 0u;
        const std::uint32_t mask = kVaultHashBuckets - 1u;
        for (std::uint32_t i = 0u; i < vault_entries_.size(); ++i) {
            if (!vault_entries_[i].valid()) continue;
            ++vault_live_pages_;
            std::uint32_t b = static_cast<std::uint32_t>(vault_entries_[i].lo) & mask;
            for (std::uint32_t step = 0u; step < kVaultHashBuckets; ++step) {
                if (vault_hash_buckets_[b] < 0) {
                    vault_hash_buckets_[b] = static_cast<std::int32_t>(i);
                    break;
                }
                b = (b + 1u) & mask;
            }
        }
    }

    std::int32_t find_vault_slot_by_hash_unlocked(const PageHash128 & h) const noexcept {
        if (!h.valid() || vault_entries_.empty()) return -1;
        const std::uint32_t mask = kVaultHashBuckets - 1u;
        std::uint32_t b = static_cast<std::uint32_t>(h.lo) & mask;
        for (std::uint32_t step = 0u; step < kVaultHashBuckets; ++step) {
            const std::int32_t s = vault_hash_buckets_[b];
            if (s < 0) return -1;
            const auto & e = vault_entries_[static_cast<std::size_t>(s)];
            if (e.valid() && e.lo == h.lo && e.hi == h.hi) {
                return s;
            }
            b = (b + 1u) & mask;
        }
        return -1;
    }

    void insert_vault_hash_bucket_unlocked(std::uint32_t slot, const PageHash128 & h) noexcept {
        const std::uint32_t mask = kVaultHashBuckets - 1u;
        std::uint32_t b = static_cast<std::uint32_t>(h.lo) & mask;
        for (std::uint32_t step = 0u; step < kVaultHashBuckets; ++step) {
            if (vault_hash_buckets_[b] < 0 || vault_hash_buckets_[b] == static_cast<std::int32_t>(slot)) {
                vault_hash_buckets_[b] = static_cast<std::int32_t>(slot);
                return;
            }
            b = (b + 1u) & mask;
        }
    }

    void touch_vault_entry_unlocked(std::uint32_t slot, std::uint64_t tick) noexcept {
        if (slot >= vault_entries_.size()) return;
        auto & e = vault_entries_[slot];
        if (!e.valid()) return;
        e.last_used = tick;
        if (e.use_count < 65535u) ++e.use_count;
        if ((++vault_age_tick_ & 511ull) == 0ull) {
            for (auto & ve : vault_entries_) {
                if (ve.valid() && ve.use_count > 1u) {
                    ve.use_count = (ve.use_count + 1u) >> 1u;
                }
            }
        }
    }

    bool ensure_vault_data_files_open_unlocked() noexcept {
#if !defined(_WIN32)
        if (!vault_enabled_) return false;
        if (vault_pages_fd_ >= 0 && vault_qidx_fd_ >= 0) return true;
        if (!ssd_dir_.empty()) {
            (void)::mkdir(ssd_dir_.c_str(), 0777);
        }
        if (vault_pages_fd_ < 0) {
            vault_pages_fd_ = open_rw_adopt_0777(vault_pages_path_);
        }
        if (vault_qidx_fd_ < 0) {
            vault_qidx_fd_ = open_rw_adopt_0777(vault_qidx_path_);
        }
        return vault_pages_fd_ >= 0 && vault_qidx_fd_ >= 0;
#else
        return false;
#endif
    }

    bool flush_vault_index_unlocked() noexcept {
        if (!vault_enabled_ || vault_idx_path_.empty()) return false;
        const auto hw = static_cast<std::uint32_t>(vault_entries_.size());
        VaultIndexFileHeader hdr{};
        std::memcpy(hdr.magic, "MG1MVID1", 8u);
        hdr.version          = 1u;
        hdr.n_layers         = n_layers_;
        hdr.k_row_bytes      = k_row_bytes_;
        hdr.v_row_bytes      = v_row_bytes_;
        hdr.high_water_slots = hw;
        hdr.num_ckpt_slots   = kMaxVaultCheckpoints;
        hdr.lru_tick         = vault_lru_tick_;
        hdr.checksum         = compute_vault_idx_checksum(
            hw > 0u ? vault_entries_.data() : nullptr, hw,
            vault_ckpts_.data(), kMaxVaultCheckpoints);
        const bool ok = write_atomic_4part_0777(
            vault_idx_path_,
            &hdr, sizeof(hdr),
            hw > 0u ? vault_entries_.data() : nullptr, std::size_t(hw) * sizeof(VaultPageEntry),
            vault_ckpts_.data(), sizeof(vault_ckpts_),
            nullptr, 0u);
        if (ok) vault_idx_dirty_ = false;
        return ok;
    }

    void load_vault_index_unlocked() noexcept {
        vault_entries_.clear();
        vault_hash_buckets_.fill(-1);
        vault_ckpts_.fill(VaultCkptSummary{});
        vault_live_pages_ = 0u;
        vault_live_ckpts_ = 0u;
        vault_lru_tick_   = 0u;
        vault_idx_dirty_  = false;
#if !defined(_WIN32)
        if (!vault_enabled_ || vault_idx_path_.empty()) return;
        const int fd = ::open(vault_idx_path_.c_str(), O_RDONLY, 0);
        if (fd < 0) return;
        VaultIndexFileHeader hdr{};
        if (!pread_exact_fd(fd, &hdr, sizeof(hdr), 0ull) ||
            std::memcmp(hdr.magic, "MG1MVID1", 8u) != 0 ||
            hdr.version != 1u ||
            hdr.n_layers != n_layers_ ||
            hdr.k_row_bytes != k_row_bytes_ ||
            hdr.v_row_bytes != v_row_bytes_ ||
            hdr.high_water_slots > kMaxVaultPages ||
            hdr.num_ckpt_slots != kMaxVaultCheckpoints) {
            ::close(fd);
            return;
        }
        std::vector<VaultPageEntry> entries(hdr.high_water_slots);
        std::array<VaultCkptSummary, kMaxVaultCheckpoints> ckpts{};
        const std::size_t entries_b = std::size_t(hdr.high_water_slots) * sizeof(VaultPageEntry);
        const bool rok =
            (entries_b == 0u || pread_exact_fd(fd, entries.data(), entries_b, sizeof(hdr))) &&
            pread_exact_fd(fd, ckpts.data(), sizeof(ckpts), sizeof(hdr) + entries_b);
        ::close(fd);
        if (!rok) return;
        if (compute_vault_idx_checksum(
                hdr.high_water_slots > 0u ? entries.data() : nullptr,
                hdr.high_water_slots,
                ckpts.data(),
                kMaxVaultCheckpoints) != hdr.checksum) {
            return;
        }

        struct stat st_pg{};
        struct stat st_qi{};
        const std::uint64_t avail_pg_slots =
            (::stat(vault_pages_path_.c_str(), &st_pg) == 0 && st_pg.st_size > 0 && page_bytes_ > 0u)
                ? (static_cast<std::uint64_t>(st_pg.st_size) / page_bytes_)
                : 0ull;
        const std::uint64_t avail_qi_slots =
            (::stat(vault_qidx_path_.c_str(), &st_qi) == 0 && st_qi.st_size > 0 && index_page_bytes_ > 0u)
                ? (static_cast<std::uint64_t>(st_qi.st_size) / index_page_bytes_)
                : 0ull;
        const std::uint64_t safe_slots = std::min<std::uint64_t>(avail_pg_slots, avail_qi_slots);
        for (std::uint32_t i = 0u; i < entries.size(); ++i) {
            if (entries[i].valid() && (i >= safe_slots || !entries[i].hash().valid())) {
                entries[i].flags = 0u;
            }
        }
        vault_entries_  = std::move(entries);
        vault_ckpts_    = ckpts;
        vault_lru_tick_ = hdr.lru_tick;
        rebuild_vault_hash_table_unlocked();
        for (std::uint32_t ci = 0u; ci < kMaxVaultCheckpoints; ++ci) {
            if (!vault_ckpts_[ci].valid) continue;
            struct stat st_ck{};
            if (::stat(vault_ckpt_path_unlocked(ci).c_str(), &st_ck) != 0 || st_ck.st_size <= 0) {
                vault_ckpts_[ci].valid = false;
                continue;
            }
            ++vault_live_ckpts_;
        }
#endif
    }

    bool read_vault_ckpt_file_unlocked(
        const std::string & cpath,
        std::uint32_t expected_pages,
        VaultCkptFileHeader & out_hdr,
        std::vector<PageHash128> & out_hashes,
        std::vector<std::uint8_t> & out_swa,
        std::vector<std::uint8_t> & out_aux) const
    {
#if !defined(_WIN32)
        const int fd = ::open(cpath.c_str(), O_RDONLY, 0);
        if (fd < 0) return false;
        if (!pread_exact_fd(fd, &out_hdr, sizeof(out_hdr), 0ull) ||
            std::memcmp(out_hdr.magic, "MG1MVCK1", 8u) != 0 ||
            out_hdr.version != 1u ||
            out_hdr.n_layers != n_layers_ ||
            out_hdr.k_row_bytes != k_row_bytes_ ||
            out_hdr.v_row_bytes != v_row_bytes_ ||
            out_hdr.num_pages != expected_pages ||
            out_hdr.swa_bytes > (96ull << 20) ||
            out_hdr.aux_bytes > (32ull << 20)) {
            ::close(fd);
            return false;
        }
        out_hashes.resize(expected_pages);
        out_swa.resize(static_cast<std::size_t>(out_hdr.swa_bytes));
        out_aux.resize(static_cast<std::size_t>(out_hdr.aux_bytes));
        std::uint64_t off = sizeof(out_hdr);
        const std::size_t hb = std::size_t(expected_pages) * sizeof(PageHash128);
        bool ok = pread_exact_fd(fd, out_hashes.data(), hb, off);
        off += hb;
        if (ok && !out_swa.empty()) {
            ok = pread_exact_fd(fd, out_swa.data(), out_swa.size(), off);
            off += out_swa.size();
        }
        if (ok && !out_aux.empty()) {
            ok = pread_exact_fd(fd, out_aux.data(), out_aux.size(), off);
        }
        ::close(fd);
        if (!ok) return false;
        const std::uint64_t want_cs = compute_vault_ckpt_checksum(
            out_hashes.data(), expected_pages,
            out_swa.empty() ? nullptr : out_swa.data(), out_swa.size(),
            out_aux.empty() ? nullptr : out_aux.data(), out_aux.size());
        return want_cs == out_hdr.checksum;
#else
        (void)cpath; (void)expected_pages; (void)out_hdr; (void)out_hashes; (void)out_swa; (void)out_aux;
        return false;
#endif
    }

    std::int32_t allocate_vault_slot_unlocked(const PageHash128 & h, std::uint64_t tick, bool * out_was_eviction) {
        if (out_was_eviction) *out_was_eviction = false;
        const std::int32_t existing = find_vault_slot_by_hash_unlocked(h);
        if (existing >= 0) {
            touch_vault_entry_unlocked(static_cast<std::uint32_t>(existing), tick);
            return existing;
        }
        for (std::uint32_t i = 0u; i < vault_entries_.size(); ++i) {
            if (!vault_entries_[i].valid()) {
                vault_entries_[i] = VaultPageEntry{ h.lo, h.hi, tick, 1u, 1u };
                ++vault_live_pages_;
                insert_vault_hash_bucket_unlocked(i, h);
                return static_cast<std::int32_t>(i);
            }
        }
        if (vault_entries_.size() < kMaxVaultPages) {
            const auto slot = static_cast<std::uint32_t>(vault_entries_.size());
            vault_entries_.push_back(VaultPageEntry{ h.lo, h.hi, tick, 1u, 1u });
            ++vault_live_pages_;
            insert_vault_hash_bucket_unlocked(slot, h);
            return static_cast<std::int32_t>(slot);
        }
        // Aged-LFU eviction across `kMaxVaultPages` (`32,768` pages = `2M` tokens)
        std::uint32_t vic = 0u;
        for (std::uint32_t i = 1u; i < kMaxVaultPages; ++i) {
            if (vault_entries_[i].use_count < vault_entries_[vic].use_count ||
                (vault_entries_[i].use_count == vault_entries_[vic].use_count &&
                 vault_entries_[i].last_used < vault_entries_[vic].last_used)) {
                vic = i;
            }
        }
        if (out_was_eviction) *out_was_eviction = true;
        vault_entries_[vic] = VaultPageEntry{ h.lo, h.hi, tick, 1u, 1u };
        rebuild_vault_hash_table_unlocked();
        return static_cast<std::int32_t>(vic);
    }

    std::int32_t store_page_into_vault_sync_unlocked(
        const PageHash128 & h,
        const std::uint8_t * page_data,
        const std::uint16_t * index_boxes)
    {
        if (!vault_enabled_ || !h.valid() || !page_data || !index_boxes) return -1;
        const std::int32_t existing = find_vault_slot_by_hash_unlocked(h);
        if (existing >= 0) {
            touch_vault_entry_unlocked(static_cast<std::uint32_t>(existing), ++vault_lru_tick_);
            ++vault_page_hits_;
            return existing;
        }
        if (!ensure_vault_data_files_open_unlocked()) return -1;
        bool evicted = false;
        const std::uint64_t tick = ++vault_lru_tick_;
        const std::int32_t slot = allocate_vault_slot_unlocked(h, tick, &evicted);
        if (slot < 0) return -1;
        const auto uslot = static_cast<std::uint32_t>(slot);
        if (!pwrite_exact_fd(vault_pages_fd_, page_data, page_bytes_, std::uint64_t(uslot) * page_bytes_) ||
            !pwrite_exact_fd(vault_qidx_fd_, index_boxes, index_page_bytes_, std::uint64_t(uslot) * index_page_bytes_)) {
            vault_entries_[uslot].flags = 0u;
            rebuild_vault_hash_table_unlocked();
            return -1;
        }
        if (evicted) {
            for (std::uint32_t g = 0u; g < kMaxLogicalPages; ++g) {
                if (page_vault_slot_[g] == slot) page_vault_slot_[g] = -1;
            }
        }
        ++vault_page_saves_;
        vault_idx_dirty_ = true;
        return slot;
    }

    void close_vault_unlocked() noexcept {
        if (vault_idx_dirty_) {
            (void)flush_vault_index_unlocked();
        }
#if !defined(_WIN32)
        if (vault_pages_fd_ >= 0) {
            ::close(vault_pages_fd_);
            vault_pages_fd_ = -1;
        }
        if (vault_qidx_fd_ >= 0) {
            ::close(vault_qidx_fd_);
            vault_qidx_fd_ = -1;
        }
#endif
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
        ++io_gen_;
        paging_active_.store(false, std::memory_order_relaxed);
        page_archived_.fill(false);
        page_on_ssd_.fill(false);
        page_async_pending_.fill(false);
        page_to_ram_slot_.fill(-1);
        page_to_frame_.fill(-1);
        page_vault_slot_.fill(-1);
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
        page_archived_[g]      = false;
        page_async_pending_[g] = false;
        page_vault_slot_[g]    = -1;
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
            hot_ram_storage_.release();
            bool mapped_direct = false;
#if GLIMMER15_KV1M_HAS_PS5_DIRECT_MEM
            // Restrict Write-Back GDDR6 Direct-Memory Hot RAM Ring expansion strictly to Head (`role_tag_ == "head"`),
            // leaving Tail's Direct RAM pool and RADV BO VA window 100% untouched (`256` pages = `39 MiB` heap ring).
            const auto pool = (role_tag_ == "head" && hot_ram_cap_pages_ > kDefaultHotRamPages)
                ? sceKernelGetDirectMemorySize()
                : static_cast<std::int64_t>(0);
            if (pool > 0) {
                struct Span { std::int64_t lo, hi; };
                Span stk[64];
                int sp = 0;
                stk[sp++] = { 0, pool };
                std::uint64_t total_avail   = 0ull;
                std::size_t   largest_avail = 0u;
                int iters = 0;
                while (sp > 0 && iters++ < 128) {
                    const Span cur = stk[--sp];
                    if (cur.hi - cur.lo < std::int64_t(PS5_KERNEL_DIRECT_ALIGNMENT)) continue;
                    std::int64_t st = -1;
                    std::size_t  av = 0u;
                    if (sceKernelAvailableDirectMemorySize(
                            cur.lo, cur.hi, PS5_KERNEL_DIRECT_ALIGNMENT, &st, &av) != 0 ||
                        av == 0u || st < cur.lo) {
                        continue;
                    }
                    total_avail += av;
                    if (av > largest_avail) largest_avail = av;
                    const std::int64_t ed = st + static_cast<std::int64_t>(av);
                    if (st > cur.lo && sp < 64) stk[sp++] = { cur.lo, st };
                    if (ed < cur.hi && sp < 64) stk[sp++] = { ed, cur.hi };
                }
                // Hard Direct-RAM safety reserve floor on Head: >= 1,664 MiB at startup (~1,760-1,816 MiB steady-state free)
                constexpr std::uint64_t reserve_floor = 1664ull << 20;
                constexpr std::uint64_t kGran = 2ull << 20;
                if (total_avail > reserve_floor + kGran && largest_avail >= kGran) {
                    const std::uint64_t max_budget = std::min<std::uint64_t>(total_avail - reserve_floor, largest_avail) & ~(kGran - 1ull);
                    std::uint32_t eff_pages = hot_ram_cap_pages_;
                    std::uint64_t need_aligned = ((std::uint64_t(eff_pages) * page_bytes_ + kGran - 1ull) / kGran) * kGran;
                    if (need_aligned > max_budget) {
                        const std::uint32_t fit_pages = static_cast<std::uint32_t>(max_budget / page_bytes_);
                        eff_pages    = std::max<std::uint32_t>(16u, std::min<std::uint32_t>(hot_ram_cap_pages_, fit_pages));
                        need_aligned = ((std::uint64_t(eff_pages) * page_bytes_ + kGran - 1ull) / kGran) * kGran;
                    }
                    if (eff_pages >= 16u && need_aligned <= max_budget) {
                        std::int64_t phys = -1;
                        const auto alloc_b = static_cast<std::size_t>(need_aligned);
                        std::size_t map_align = static_cast<std::size_t>(kGran);
                        if (sceKernelAllocateDirectMemory(
                                0, pool, alloc_b, map_align,
                                PS5_KERNEL_DIRECT_TYPE_CPU, &phys) != 0 || phys < 0) {
                            phys = -1;
                            map_align = PS5_KERNEL_DIRECT_ALIGNMENT;
                            (void)sceKernelAllocateDirectMemory(
                                0, pool, alloc_b, map_align,
                                PS5_KERNEL_DIRECT_TYPE_CPU, &phys);
                        }
                        if (phys >= 0) {
                            // Map inside `PS5_AI_DATA_VA_BASE .. PS5_AI_DATA_VA_END` (`[0x7d00000000, 0x8000000000)`),
                            // strictly disjoint from RADV's `[0x4000000000, 0x7d00000000)` BO granule hint region!
                            constexpr std::uintptr_t kRadvBoVaLo = 0x4000000000ull;
                            constexpr std::uintptr_t kDataVaBase = 0x7d00000000ull;
                            constexpr std::uintptr_t kHotRamHint = 0x7f00000000ull;
                            void * addr = reinterpret_cast<void *>(kHotRamHint);
                            if (sceKernelMapDirectMemory(
                                    &addr, alloc_b,
                                    PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                    0, phys, map_align) == 0 && addr != nullptr) {
                                const auto va = reinterpret_cast<std::uintptr_t>(addr);
                                const bool va_disjoint = (va >= kDataVaBase) || (va + alloc_b <= kRadvBoVaLo);
                                if (va_disjoint) {
                                    hot_ram_cap_pages_                  = eff_pages;
                                    hot_ram_storage_.direct_ptr         = static_cast<std::uint8_t *>(addr);
                                    hot_ram_storage_.direct_phys        = phys;
                                    hot_ram_storage_.direct_alloc_bytes = alloc_b;
                                    hot_ram_storage_.logical_bytes      = std::size_t(eff_pages) * page_bytes_;
                                    mapped_direct                       = true;
                                } else {
                                    (void)sceKernelMunmap(addr, alloc_b);
                                    (void)sceKernelReleaseDirectMemory(phys, alloc_b);
                                }
                            } else {
                                (void)sceKernelReleaseDirectMemory(phys, alloc_b);
                            }
                        }
                    }
                }
                if (!mapped_direct && hot_ram_cap_pages_ > kDefaultHotRamPages) {
                    // Never allow > 256 pages (~45 MiB) to spill into PS5's 419 MiB Flexible Memory pool
                    hot_ram_cap_pages_ = kDefaultHotRamPages;
                }
            }
#endif
            if (!mapped_direct) {
                const std::size_t fb_bytes = std::size_t(hot_ram_cap_pages_) * page_bytes_;
                hot_ram_storage_.heap_fallback.assign(fb_bytes, 0u);
                hot_ram_storage_.logical_bytes = fb_bytes;
            }
            ram_slot_to_page_.assign(hot_ram_cap_pages_, -1);
            ram_ring_hand_ = 0u;
        }
        if (scratch_page_.size() != page_bytes_) {
            scratch_page_.assign(page_bytes_, 0u);
        }
        return hot_ram_storage_.data() != nullptr;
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

    bool pread_page_from_ssd_or_vault_unlocked(std::uint32_t page_id, std::uint8_t * dst) {
#if !defined(_WIN32)
        if (!dst || page_id >= kMaxLogicalPages) return false;
        const std::int32_t vs = page_vault_slot_[page_id];
        if (vs >= 0) {
            if (!ensure_vault_data_files_open_unlocked()) return false;
            const std::uint64_t off = static_cast<std::uint64_t>(static_cast<std::uint32_t>(vs)) * page_bytes_;
            if (pread_exact_fd(vault_pages_fd_, dst, page_bytes_, off)) {
                ++ssd_tier_reads_;
                return true;
            }
        }
        if (ssd_fd_ < 0 || !page_on_ssd_[page_id]) return false;
        const std::uint64_t base_off = std::uint64_t(page_id) * page_bytes_;
        if (!pread_exact_fd(ssd_fd_, dst, page_bytes_, base_off)) return false;
        ++ssd_tier_reads_;
        return true;
#else
        (void)page_id;
        (void)dst;
        return false;
#endif
    }

    std::uint8_t * insert_into_hot_ram_ring_unlocked(
        std::uint32_t page_id,
        bool allow_async_spill = false,
        std::unique_lock<std::mutex> * opt_lk = nullptr)
    {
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
            if (page_async_pending_[ug] && opt_lk != nullptr) {
                wait_async_idle_unlocked(*opt_lk);
            }
            if (page_archived_[ug] && !page_on_ssd_[ug]) {
                if (page_vault_slot_[ug] >= 0) {
                    // Already persisted in the Content-Addressable NVMe Vault by `io_thread_` — zero duplicate SSD write!
                    page_on_ssd_[ug] = true;
                    ++active_ssd_pages_;
                } else if (allow_async_spill && io_thread_.joinable() && !ssd_path_.empty()) {
                    if (!ensure_ssd_open_unlocked()) {
                        return nullptr;
                    }
                    AsyncIoJob spill{};
                    spill.kind    = AsyncJobKind::SpillSsd;
                    spill.gen     = io_gen_;
                    spill.page_id = ug;
                    spill.data    = acquire_io_buf_unlocked();
                    std::memcpy(spill.data.data(), slot_ptr, page_bytes_);
                    page_on_ssd_[ug] = true;
                    ++active_ssd_pages_;
                    ++ssd_tier_writes_;
                    ++async_io_jobs_;
                    io_queue_.push_back(std::move(spill));
                    io_cv_.notify_one();
                } else {
                    if (!pwrite_page_to_ssd_unlocked(ug, slot_ptr)) {
                        return nullptr;
                    }
                }
            }
            page_to_ram_slot_[ug] = -1;
        }

        ram_slot_to_page_[slot]    = static_cast<std::int32_t>(page_id);
        page_to_ram_slot_[page_id] = static_cast<std::int16_t>(slot);
        return slot_ptr;
    }

    const std::uint8_t * fetch_archived_page_bytes_unlocked(
        std::uint32_t page_id,
        std::unique_lock<std::mutex> * opt_lk = nullptr)
    {
        if (page_id >= kMaxLogicalPages || !page_archived_[page_id]) return nullptr;
        const std::int16_t rs = page_to_ram_slot_[page_id];
        if (rs >= 0) {
            ++ram_tier_hits_;
            return hot_ram_storage_.data() + std::size_t(rs) * page_bytes_;
        }
        if (opt_lk != nullptr) {
            wait_async_idle_unlocked(*opt_lk);
        }
        if (!page_on_ssd_[page_id] && page_vault_slot_[page_id] < 0) return nullptr;
        std::uint8_t * prom_ptr = insert_into_hot_ram_ring_unlocked(page_id, /*allow_async_spill=*/false, opt_lk);
        if (!prom_ptr) return nullptr;
        if (!pread_page_from_ssd_or_vault_unlocked(page_id, prom_ptr)) {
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

    void compute_page_k_q8_0_boxes(const std::uint8_t * page_data, std::uint16_t * out_all_layers_boxes) const noexcept {
        constexpr std::uint32_t kBlocksPerRow    = kKvDim / 32u; // 8 blocks of 32 dims = 256 dims
        constexpr std::size_t   kU16PerLayerPage = 2u * kKvDim;  // 512 uint16_t = 1,024 B
        for (std::uint32_t l = 0u; l < n_layers_; ++l) {
            std::uint16_t * box_dst = out_all_layers_boxes + std::size_t(l) * kU16PerLayerPage;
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

    void index_page_k_q8_0_unlocked(std::uint32_t page_id, const std::uint8_t * page_data) {
        std::uint16_t * box_dst = ensure_index_box_ptr_unlocked(page_id, 0u);
        if (!box_dst) return;
        compute_page_k_q8_0_boxes(page_data, box_dst);
    }

    void io_worker_loop() noexcept {
        std::vector<std::uint16_t> box_tmp;
        std::uint32_t unsaved_vault_writes = 0u;
        for (;;) {
            AsyncIoJob job;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                io_cv_.wait(lk, [&]() { return io_stop_ || !io_queue_.empty(); });
                if (io_stop_ && io_queue_.empty()) {
                    return;
                }
                job = std::move(io_queue_.front());
                io_queue_.pop_front();
                io_inflight_ = true;
            }

            // Execute AVX2 Quest bounding-box indexing + NVMe SSD / Persistent Vault `pwrite` completely outside `mtx_`!
            std::int32_t committed_vslot = -1;
            if (job.kind == AsyncJobKind::SpillSsd) {
                if (ssd_fd_ >= 0 && !job.data.empty()) {
                    (void)pwrite_exact_fd(ssd_fd_, job.data.data(), page_bytes_, std::uint64_t(job.page_id) * page_bytes_);
                }
            } else if (job.kind == AsyncJobKind::SaveCheckpoint) {
                if (vault_enabled_ && job.ckpt_pages >= 32u && job.ckpt_hashes.size() == job.ckpt_pages) {
                    bool all_pages_ok = true;
                    const std::uint64_t tick = ++vault_lru_tick_;
                    for (std::uint32_t g = 0u; g < job.ckpt_pages; ++g) {
                        const PageHash128 & ph = job.ckpt_hashes[g];
                        std::int32_t vs = ph.valid() ? find_vault_slot_by_hash_unlocked(ph) : -1;
                        if (vs < 0) {
                            // Fallback if a page was archived prior to `set_prompt_page_hashes`: fetch under `mtx_` & store!
                            std::vector<std::uint8_t> fb_page;
                            std::vector<std::uint16_t> fb_box;
                            {
                                std::lock_guard<std::mutex> lk(mtx_);
                                if (job.gen == io_gen_ && g < kMaxLogicalPages && page_archived_[g]) {
                                    const std::uint8_t * pb = fetch_archived_page_bytes_unlocked(g);
                                    const std::uint16_t * qb = get_index_box_ptr_unlocked(g, 0u);
                                    if (pb && qb) {
                                        fb_page.assign(pb, pb + page_bytes_);
                                        fb_box.assign(qb, qb + std::size_t(n_layers_) * 2u * kKvDim);
                                    }
                                }
                            }
                            if (!fb_page.empty() && !fb_box.empty()) {
                                vs = store_page_into_vault_sync_unlocked(ph, fb_page.data(), fb_box.data());
                            }
                        }
                        if (vs < 0) {
                            all_pages_ok = false;
                            break;
                        }
                        touch_vault_entry_unlocked(static_cast<std::uint32_t>(vs), tick);
                        if (job.gen == io_gen_ && g < kMaxLogicalPages) {
                            std::lock_guard<std::mutex> lk(mtx_);
                            if (job.gen == io_gen_ && page_archived_[g] && page_vault_slot_[g] < 0) {
                                page_vault_slot_[g] = vs;
                            }
                        }
                    }

                    if (all_pages_ok) {
                        const PageHash128 tip_hash = job.ckpt_hashes[job.ckpt_pages - 1u];
                        int ck_idx = -1;
                        for (std::uint32_t ci = 0u; ci < kMaxVaultCheckpoints; ++ci) {
                            if (vault_ckpts_[ci].valid &&
                                vault_ckpts_[ci].num_pages == job.ckpt_pages &&
                                vault_ckpts_[ci].tip_hash == tip_hash) {
                                ck_idx = static_cast<int>(ci);
                                break;
                            }
                        }
                        if (ck_idx < 0) {
                            for (std::uint32_t ci = 0u; ci < kMaxVaultCheckpoints; ++ci) {
                                if (!vault_ckpts_[ci].valid) {
                                    ck_idx = static_cast<int>(ci);
                                    break;
                                }
                            }
                        }
                        if (ck_idx < 0) {
                            ck_idx = 0;
                            for (std::uint32_t ci = 1u; ci < kMaxVaultCheckpoints; ++ci) {
                                if (vault_ckpts_[ci].use_count < vault_ckpts_[static_cast<std::size_t>(ck_idx)].use_count ||
                                    (vault_ckpts_[ci].use_count == vault_ckpts_[static_cast<std::size_t>(ck_idx)].use_count &&
                                     vault_ckpts_[ci].last_used < vault_ckpts_[static_cast<std::size_t>(ck_idx)].last_used)) {
                                    ck_idx = static_cast<int>(ci);
                                }
                            }
                        }

                        VaultCkptFileHeader chdr{};
                        std::memcpy(chdr.magic, "MG1MVCK1", 8u);
                        chdr.version     = 1u;
                        chdr.n_layers    = n_layers_;
                        chdr.k_row_bytes = k_row_bytes_;
                        chdr.v_row_bytes = v_row_bytes_;
                        chdr.num_pages   = job.ckpt_pages;
                        chdr.tip_hash    = tip_hash;
                        chdr.swa_bytes   = job.data.size();
                        chdr.aux_bytes   = job.ckpt_aux.size();
                        chdr.checksum    = compute_vault_ckpt_checksum(
                            job.ckpt_hashes.data(), job.ckpt_pages,
                            job.data.empty() ? nullptr : job.data.data(), job.data.size(),
                            job.ckpt_aux.empty() ? nullptr : job.ckpt_aux.data(), job.ckpt_aux.size());

                        const std::string cpath = vault_ckpt_path_unlocked(static_cast<std::uint32_t>(ck_idx));
                        if (write_atomic_4part_0777(
                                cpath,
                                &chdr, sizeof(chdr),
                                job.ckpt_hashes.data(), std::size_t(job.ckpt_pages) * sizeof(PageHash128),
                                job.data.empty() ? nullptr : job.data.data(), job.data.size(),
                                job.ckpt_aux.empty() ? nullptr : job.ckpt_aux.data(), job.ckpt_aux.size())) {
                            auto & cs = vault_ckpts_[static_cast<std::size_t>(ck_idx)];
                            const bool was_valid = cs.valid;
                            const bool same_key  = was_valid && (cs.num_pages == job.ckpt_pages) && (cs.tip_hash == tip_hash);
                            cs.valid     = true;
                            cs.num_pages = job.ckpt_pages;
                            cs.use_count = same_key ? std::min<std::uint32_t>(65535u, cs.use_count + 1u) : 1u;
                            cs.tip_hash  = tip_hash;
                            cs.last_used = tick;
                            cs.swa_bytes = chdr.swa_bytes;
                            cs.aux_bytes = chdr.aux_bytes;
                            cs.checksum  = chdr.checksum;
                            if (!was_valid) ++vault_live_ckpts_;
                            ++vault_ckpt_saves_;
                            vault_idx_dirty_ = true;
                            (void)flush_vault_index_unlocked();
                        }
                    }
                }
            } else {
                const std::size_t need_u16 = std::size_t(n_layers_) * 2u * kKvDim;
                if (box_tmp.size() != need_u16) {
                    box_tmp.resize(need_u16);
                }
                compute_page_k_q8_0_boxes(job.data.data(), box_tmp.data());

                if (vault_enabled_ && job.hash.valid()) {
                    const std::int32_t existing = find_vault_slot_by_hash_unlocked(job.hash);
                    if (existing >= 0) {
                        touch_vault_entry_unlocked(static_cast<std::uint32_t>(existing), ++vault_lru_tick_);
                        ++vault_page_hits_;
                        committed_vslot = existing;
                    } else if (ensure_vault_data_files_open_unlocked()) {
                        bool evicted = false;
                        const std::uint64_t tick = ++vault_lru_tick_;
                        const std::int32_t slot = allocate_vault_slot_unlocked(job.hash, tick, &evicted);
                        if (slot >= 0) {
                            const auto uslot = static_cast<std::uint32_t>(slot);
                            const bool wok =
                                pwrite_exact_fd(vault_pages_fd_, job.data.data(), page_bytes_, std::uint64_t(uslot) * page_bytes_) &&
                                pwrite_exact_fd(vault_qidx_fd_, box_tmp.data(), index_page_bytes_, std::uint64_t(uslot) * index_page_bytes_);
                            if (wok) {
                                committed_vslot  = (evicted ? -(slot + 2) : slot); // encode eviction flag for commit step
                                ++vault_page_saves_;
                                vault_idx_dirty_ = true;
                                if ((++unsaved_vault_writes & 255u) == 0u) {
                                    (void)flush_vault_index_unlocked();
                                }
                            } else {
                                vault_entries_[uslot].flags = 0u;
                                rebuild_vault_hash_table_unlocked();
                            }
                        }
                    }
                }
            }

            {
                std::lock_guard<std::mutex> lk(mtx_);
                if (job.kind == AsyncJobKind::IndexAndVault && job.gen == io_gen_ &&
                    job.page_id < kMaxLogicalPages && page_archived_[job.page_id]) {
                    std::uint16_t * box_dst = ensure_index_box_ptr_unlocked(job.page_id, 0u);
                    if (box_dst && !box_tmp.empty()) {
                        std::memcpy(box_dst, box_tmp.data(), index_page_bytes_);
                    }
                    if (committed_vslot != -1) {
                        bool was_ev = false;
                        std::int32_t real_slot = committed_vslot;
                        if (committed_vslot <= -2) {
                            was_ev    = true;
                            real_slot = -(committed_vslot + 2);
                        }
                        if (was_ev) {
                            for (std::uint32_t g = 0u; g < kMaxLogicalPages; ++g) {
                                if (page_vault_slot_[g] == real_slot) page_vault_slot_[g] = -1;
                            }
                        }
                        page_vault_slot_[job.page_id] = real_slot;
                    }
                    page_async_pending_[job.page_id] = false;
                }
                release_io_buf_unlocked(std::move(job.data));
                io_inflight_ = false;
                if (io_queue_.empty()) {
                    io_done_cv_.notify_all();
                }
            }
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

    bool archive_frame_unlocked(
        void * backend_ctx,
        std::uint32_t frame_idx,
        std::uint32_t page_id,
        std::unique_lock<std::mutex> * opt_lk = nullptr)
    {
        if (page_id >= kMaxLogicalPages) return false;
        if (page_archived_[page_id]) return true;
        std::uint8_t * dst_ram = insert_into_hot_ram_ring_unlocked(page_id, /*allow_async_spill=*/true, opt_lk);
        if (!dst_ram) return false;
        if (!ops_.read_frame(backend_ctx, frame_idx, dst_ram, page_bytes_)) {
            ram_slot_to_page_[static_cast<std::size_t>(page_to_ram_slot_[page_id])] = -1;
            page_to_ram_slot_[page_id] = -1;
            return false;
        }
        page_archived_[page_id] = true;
        ++active_archived_pages_;
        ++pages_archived_total_;

        if (io_thread_.joinable()) {
            // Ensure slab memory is pre-allocated under `mtx_` so `index_slabs_` array never reallocates asynchronously.
            (void)ensure_index_box_ptr_unlocked(page_id, 0u);
            AsyncIoJob job{};
            job.kind    = AsyncJobKind::IndexAndVault;
            job.gen     = io_gen_;
            job.page_id = page_id;
            job.hash    = (page_id < active_prompt_hashes_.size()) ? active_prompt_hashes_[page_id] : PageHash128{};
            job.data    = acquire_io_buf_unlocked();
            std::memcpy(job.data.data(), dst_ram, page_bytes_);
            page_async_pending_[page_id] = true;
            ++async_io_jobs_;
            io_queue_.push_back(std::move(job));
            io_cv_.notify_one();
        } else {
            index_page_k_q8_0_unlocked(page_id, dst_ram);
        }
        return true;
    }

    bool archive_completed_from_scan_unlocked(
        void * backend_ctx,
        const std::array<std::int32_t, kPhysicalFrames> & pos0,
        const std::array<std::uint8_t, kPhysicalFrames> & cnt,
        std::unique_lock<std::mutex> * opt_lk = nullptr)
    {
        for (std::uint32_t f = 0u; f < kPhysicalFrames; ++f) {
            if (cnt[f] == kPageTokens && pos0[f] >= 0 && (static_cast<std::uint32_t>(pos0[f]) % kPageTokens) == 0u) {
                const std::uint32_t g = static_cast<std::uint32_t>(pos0[f]) / kPageTokens;
                if (g < kMaxLogicalPages && !page_archived_[g]) {
                    if (!archive_frame_unlocked(backend_ctx, f, g, opt_lk)) {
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
        std::uint32_t batch_count,
        std::unique_lock<std::mutex> * opt_lk = nullptr)
    {
        std::array<std::int32_t, kPhysicalFrames> pos0{};
        std::array<std::uint8_t, kPhysicalFrames> cnt{};
        if (ops_.scan_frames(backend_ctx, pos0.data(), cnt.data()) < 0) {
            return false;
        }
        if (!archive_completed_from_scan_unlocked(backend_ctx, pos0, cnt, opt_lk)) {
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
                : fetch_archived_page_bytes_unlocked(g_done, opt_lk);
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

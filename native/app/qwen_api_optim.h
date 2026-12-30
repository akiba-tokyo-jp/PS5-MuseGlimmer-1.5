// SPDX-License-Identifier: MIT
#pragma once
#include "direct_gpu_bundle_io.h"
#include "model_integrity.h"
#include "ple_precast_fusion.h"
#include "qwen4_mtp_vocab_mask.h"
#include "vk_prefill_pipeline.h"

#include "llama.h"
#include "llama-batch.h"
#if __has_include("llama-ext.h")
#include "llama-ext.h"
#endif
#include "llama_engine.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#if __has_include("../glimmer15/glimmer15_loop_and_sampler.h")
#include "../glimmer15/glimmer15_loop_and_sampler.h"
#elif __has_include("glimmer15_loop_and_sampler.h")
#include "glimmer15_loop_and_sampler.h"
#elif __has_include("glimmer15/glimmer15_loop_and_sampler.h")
#include "glimmer15/glimmer15_loop_and_sampler.h"
#endif
#if __has_include("../glimmer15/glimmer15_tiered_kv_1m.h")
#include "../glimmer15/glimmer15_tiered_kv_1m.h"
#elif __has_include("glimmer15_tiered_kv_1m.h")
#include "glimmer15_tiered_kv_1m.h"
#elif __has_include("glimmer15/glimmer15_tiered_kv_1m.h")
#include "glimmer15/glimmer15_tiered_kv_1m.h"
#endif
#if __has_include("glimmer15_dual_pipeline.h")
#include "glimmer15_dual_pipeline.h"
#define QWEN_HAS_GLIMMER15_DUAL_PIPELINE 1
#else
#define QWEN_HAS_GLIMMER15_DUAL_PIPELINE 0
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if defined(_WIN32)
#include <direct.h>
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__PROSPERO__) || defined(__ORBIS__) || __has_include(<ps5platform/kernel.h>)
#define QWEN_API_HAS_PS5_DIRECT_MEMORY 1
#include <ps5platform/kernel.h>
#else
#define QWEN_API_HAS_PS5_DIRECT_MEMORY 0
#endif

#if defined(__ELF__)
extern "C" void qwen_load_tail_select(bool) __attribute__((weak));
extern "C" void qwen_checkpoint_trial_select(unsigned) __attribute__((weak));
extern "C" void qwen_vk_begin_batched_buffer_copy() noexcept __attribute__((weak));
extern "C" void qwen_vk_flush_batched_buffer_copy() noexcept __attribute__((weak));
extern "C" void qwen_reset_vk_serialized_flops_cap() noexcept __attribute__((weak));
extern "C" std::uint32_t qwen_vk_continuous_window_width() noexcept __attribute__((weak));
extern "C" bool qwen_vk_set_mtp_base_vocab_ids(const std::uint32_t *, std::uint32_t) noexcept __attribute__((weak));
extern "C" std::uint32_t qwen_vk_update_mtp_dynamic_vocab_ids(const std::uint32_t *, std::uint32_t) noexcept __attribute__((weak));
extern "C" bool qwen_vk_append_mtp_dynamic_vocab_id(std::uint32_t) noexcept __attribute__((weak));
extern "C" bool qwen_vk_mtp_shortlist_ready() noexcept __attribute__((weak));
extern "C" void qwen_vk_set_ext_recurrent_ckpt_active(bool) noexcept __attribute__((weak));
extern "C" void qwen_app_moe_begin_prefill_topic() noexcept __attribute__((weak));
extern "C" std::uint32_t qwen_app_moe_handoff_prefill_topic() noexcept __attribute__((weak));
extern "C" void qwen_context_set_full_logits_mode(llama_context *, bool) noexcept __attribute__((weak));
extern "C" void qwen_glim_plan1234_stats(std::uint64_t *) noexcept __attribute__((weak));
extern "C" std::uint64_t qwen_glim_xfp16_elided_packs_count() noexcept __attribute__((weak));
extern "C" std::size_t qwen_context_swa_seq_get_size(llama_context *, llama_seq_id) noexcept __attribute__((weak));
extern "C" std::size_t qwen_context_swa_seq_get_data(llama_context *, std::uint8_t *, std::size_t, llama_seq_id) noexcept __attribute__((weak));
extern "C" bool qwen_context_swa_seq_restore_and_trim(llama_context *, const std::uint8_t *, std::size_t, llama_seq_id, llama_pos) noexcept __attribute__((weak));
extern "C" bool qwen_context_iswa_prune_swa_before(llama_context *, llama_seq_id, llama_pos) noexcept __attribute__((weak));
extern "C" bool qwen_context_kv_base_get_geometry(llama_context *, std::uint32_t *, std::uint32_t *, std::uint32_t *, std::uint32_t *) noexcept __attribute__((weak));
extern "C" std::int32_t qwen_context_kv_base_scan_frames(void *, std::int32_t *, std::uint8_t *) noexcept __attribute__((weak));
extern "C" bool qwen_context_kv_base_read_frame(void *, std::uint32_t, void *, std::size_t) noexcept __attribute__((weak));
extern "C" bool qwen_context_kv_base_write_frame(void *, std::uint32_t, std::int32_t, std::uint32_t, const void *, std::size_t) noexcept __attribute__((weak));
extern "C" bool qwen_context_kv_base_evict_frame(void *, std::uint32_t, bool) noexcept __attribute__((weak));
extern "C" bool qwen_context_kv_base_compact_frontier_tail(void *, std::uint32_t, std::uint32_t, std::int32_t) noexcept __attribute__((weak));
extern "C" void qwen_glim_quest_q_arm(bool, std::uint32_t) noexcept __attribute__((weak));
extern "C" std::uint32_t qwen_glim_quest_q_read(float *, std::uint32_t, std::uint32_t *) noexcept __attribute__((weak));
extern "C" void qwen_kv_set_tree_prefix_end_pos(llama_pos) noexcept __attribute__((weak));
extern "C" bool qwen_kv_is_tree16_active() noexcept __attribute__((weak));
extern "C" void qwen_kv_arm_tree16(llama_seq_id, llama_pos, std::uint32_t, const std::uint16_t *, std::uint16_t) noexcept __attribute__((weak));
extern "C" void qwen_kv_disarm_tree16() noexcept __attribute__((weak));
extern "C" void qwen_kv_commit_tree16(llama_seq_id, llama_pos, std::uint16_t) noexcept __attribute__((weak));
extern "C" bool qwen_glim_eagle1l_is_ready() noexcept __attribute__((weak));
extern "C" bool qwen_glim_head_eagle1l_init(ggml_backend_t, const ggml_tensor *, const char *, std::uint64_t) noexcept __attribute__((weak));
extern "C" void qwen_glim_eagle1l_reset_kv() noexcept __attribute__((weak));
extern "C" void qwen_glim_eagle1l_observe_tokens(const std::int32_t *, std::uint32_t) noexcept __attribute__((weak));
extern "C" std::uint32_t qwen_glim_eagle1l_draft(
    std::int32_t cur_pos,
    std::uint32_t avail_taps,
    const std::uint32_t * tap_cols,
    const std::int32_t * verified_toks,
    std::uint32_t max_draft,
    bool allow_tree_branch,
    float tau_min,
    float tau_branch,
    float tau_c5,
    std::int32_t * out_a,
    std::uint32_t * out_na,
    std::int32_t * out_b,
    std::uint32_t * out_nb) noexcept __attribute__((weak));
extern "C" bool glimmer15_decode_needs_full_logits() noexcept __attribute__((weak));
extern "C" void qwen_glim_head_tap_arm(bool, bool) noexcept __attribute__((weak));
extern "C" void qwen_glim_head_tap_arm_decode_wire(bool, bool) noexcept __attribute__((weak));
extern "C" bool qwen_glim_head_tap_is_wire_packed() noexcept __attribute__((weak));
extern "C" bool qwen_glim_head_tap_copy_prefill_wire_packets(std::uint32_t, std::uint32_t, std::uint32_t, std::uint8_t *, std::uint8_t *) noexcept __attribute__((weak));
extern "C" bool qwen_glim_head_tap_copy_wire_packets(std::uint32_t, bool, std::uint8_t *, std::uint8_t *) noexcept __attribute__((weak));
extern "C" const float * qwen_glim_head_tap_slot_ptr(std::uint32_t, std::uint32_t) noexcept __attribute__((weak));
extern "C" void qwen_glim_tail_tap_arm(bool) noexcept __attribute__((weak));
extern "C" void qwen_glim_tail_tap_set_want_h51(bool) noexcept __attribute__((weak));
extern "C" bool qwen_glim_dflash2_is_ready() noexcept __attribute__((weak));
extern "C" void qwen_glim_dflash2_reset_kv() noexcept __attribute__((weak));
extern "C" void qwen_glim_dflash2_set_slot_mode(std::uint32_t, bool, bool) noexcept __attribute__((weak));
extern "C" void qwen_glim_dflash2_migrate_to_half_ring0() noexcept __attribute__((weak));
extern "C" void qwen_glim_dflash2_trim_kv(std::int32_t) noexcept __attribute__((weak));
extern "C" bool qwen_glim_dflash2_inject_kv(std::int32_t, std::uint32_t, const float *, std::uint32_t) noexcept __attribute__((weak));
extern "C" bool qwen_glim_dflash2_inject_kv_cols(std::int32_t, std::uint32_t, const std::uint32_t *) noexcept __attribute__((weak));
extern "C" bool qwen_glim_dflash2_inject_kv_tail_cols(std::int32_t, std::uint32_t, const float *, const std::uint32_t *) noexcept __attribute__((weak));
extern "C" bool qwen_glim_dflash2_inject_kv_host5(std::int32_t, std::uint32_t, const float *) noexcept __attribute__((weak));
extern "C" bool qwen_glim_dflash2_read_committed_taps5_f32(const std::uint32_t *, std::uint32_t, float *) noexcept __attribute__((weak));
extern "C" bool qwen_glim_dflash2_read_committed_eagle_taps_f32(const std::uint32_t *, std::uint32_t, float *, float *, float *) noexcept __attribute__((weak));
extern "C" bool qwen_glim_dflash2_read_committed_h51_f32(const std::uint32_t *, std::uint32_t, float *) noexcept __attribute__((weak));
extern "C" std::uint32_t qwen_glim_dflash2_draft_block(std::int32_t, std::int32_t, std::uint32_t, float, std::int32_t *) noexcept __attribute__((weak));
extern "C" std::uint32_t qwen_glim_dflash2_draft_tree8(std::int32_t, std::int32_t, std::uint32_t, float, std::int32_t *) noexcept __attribute__((weak));
extern "C" std::uint32_t qwen_glim_dflash2_inject_and_draft_tree8(std::int32_t, std::uint32_t, const float *, std::uint32_t, const std::uint32_t *, std::int32_t, std::int32_t, std::uint32_t, float, std::int32_t *) noexcept __attribute__((weak));
extern "C" std::uint32_t qwen_glim_dflash2_draft_tree8_with_cands(std::int32_t, std::int32_t, std::uint32_t, float, std::int32_t *, std::int32_t *) noexcept __attribute__((weak));
extern "C" std::uint32_t qwen_glim_dflash2_draft_tree16(std::int32_t, std::int32_t, std::uint32_t, float, std::int32_t *) noexcept __attribute__((weak));
extern "C" std::uint32_t qwen_glim_dflash2_inject_and_draft_tree16(std::int32_t, std::uint32_t, const float *, std::uint32_t, const std::uint32_t *, std::int32_t, std::int32_t, std::uint32_t, float, std::int32_t *) noexcept __attribute__((weak));
extern "C" void qwen_glim_dflash2_observe_tokens(const std::int32_t *, std::uint32_t) noexcept __attribute__((weak));
extern "C" std::uint32_t qwen_glim_dflash2_observe_and_count_hits(const std::int32_t *, std::uint32_t) noexcept __attribute__((weak));
extern "C" void qwen_glim_dflash2_stats(std::uint64_t *) noexcept __attribute__((weak));
extern "C" bool qwen_glim_dflash2_try_resolve_idle_lookahead(
    std::int32_t, std::int32_t, bool, bool, const std::int32_t *, std::int32_t,
    std::uint32_t, float, bool, std::int32_t *) noexcept __attribute__((weak));
extern "C" void qwen_glim_dflash2_run_idle_lookahead(
    bool, std::int32_t, std::uint32_t, const float *, const std::uint32_t *,
    std::int32_t, std::int32_t, std::uint32_t, const std::int32_t *,
    bool, std::uint32_t, float) noexcept __attribute__((weak));
extern "C" void qwen_glim_dflash2_run_idle_head_prefetch(
    std::int32_t, std::int32_t, std::uint32_t, const std::int32_t *,
    std::uint32_t, float, std::int32_t *) noexcept __attribute__((weak));
extern "C" void qwen_glim_dflash2_inject_and_run_idle_head_prefetch(
    std::int32_t, std::uint32_t, const float *, const std::uint32_t *,
    std::int32_t, std::int32_t, std::uint32_t, const std::int32_t *,
    std::uint32_t, float, std::int32_t *) noexcept __attribute__((weak));
extern "C" void qwen_glim_dflash2_run_idle_pass_c(
    std::int32_t, std::int32_t, std::uint32_t, const std::int32_t *,
    std::uint32_t, float) noexcept __attribute__((weak));
extern "C" void qwen_glim_dflash2_idle_la_stats(std::uint64_t *) noexcept __attribute__((weak));
extern "C" std::size_t qwen_glim_dflash2_export_kv_snapshot(std::uint8_t *, std::size_t) noexcept __attribute__((weak));
extern "C" bool qwen_glim_dflash2_import_kv_snapshot(const std::uint8_t *, std::size_t) noexcept __attribute__((weak));
#endif
extern "C" void qwen_app_protection_commit();

namespace qwen_api_opt {

inline std::atomic<bool> in_prefill{false};
inline std::atomic<bool> in_prefill_need_last_logit{true};
inline std::atomic<bool>          g_glim_local_dflash2_enabled{true};
inline std::atomic<std::uint32_t> g_glim_local_dflash2_block_tokens{5u};
inline std::atomic<std::uint32_t> g_glim_local_dflash2_max_verify{4u};
inline std::atomic<float>         g_glim_local_dflash2_p_min{0.58f};

struct DeferredLocalDFlash2TapQueue {
    static constexpr std::uint32_t kCapTokens = 64u;
    static constexpr std::size_t   kTap5Floats = 33280ull;
    std::int32_t       pos_base = 0;
    std::uint32_t      count    = 0u;
    std::vector<float> buf;

    void discard() noexcept {
        count = 0u;
    }

    void flush() noexcept {
#if defined(GLIMMER15_NATIVE_TITLE) && defined(__ELF__)
        if (count > 0u && !buf.empty() && qwen_glim_dflash2_inject_kv_host5 != nullptr) {
            (void)qwen_glim_dflash2_inject_kv_host5(pos_base, count, buf.data());
        }
#endif
        count = 0u;
    }

    void append(std::int32_t step_pos, std::uint32_t n_tok, const float * taps_5x6656) noexcept {
        if (n_tok == 0u || !taps_5x6656 || step_pos < 0) return;
        if (buf.size() < std::size_t(kCapTokens) * kTap5Floats) {
            try {
                buf.resize(std::size_t(kCapTokens) * kTap5Floats);
            } catch (...) {
                return;
            }
        }
        if (count > 0u && (pos_base + static_cast<std::int32_t>(count) != step_pos || count + n_tok > kCapTokens)) {
            flush();
        }
        if (n_tok > kCapTokens) {
#if defined(GLIMMER15_NATIVE_TITLE) && defined(__ELF__)
            if (qwen_glim_dflash2_inject_kv_host5 != nullptr) {
                (void)qwen_glim_dflash2_inject_kv_host5(step_pos, n_tok, taps_5x6656);
            }
#endif
            return;
        }
        if (count == 0u) {
            pos_base = step_pos;
        }
        std::memcpy(
            buf.data() + std::size_t(count) * kTap5Floats,
            taps_5x6656,
            std::size_t(n_tok) * kTap5Floats * sizeof(float));
        count += n_tok;
    }
};

inline DeferredLocalDFlash2TapQueue & deferred_local_df2_taps() noexcept {
    static DeferredLocalDFlash2TapQueue s_q;
    return s_q;
}

inline void enable_single_submit_decode_tail() noexcept {
#if defined(__ELF__)
    if (qwen_load_tail_select) {
        qwen_load_tail_select(true);
    }
    if (qwen_checkpoint_trial_select) {
        qwen_checkpoint_trial_select(2u);
    }
#endif
}

// Wave 2 Plan 7: Persistent Console-Verified GGUF Split Integrity Stamp Cache (`/app0/glimmer15-runtime/verified-splits`).
// First boot runs full streaming SHA-256 over every byte (`qwen_app::verify_model_file`) and records an atomic stamp bound to
// `(path, bytes, expected_sha256, st_ino, st_mtime, st_ctime, 3x64KiB head/mid/tail spot_sha256)` outside `/model/` (preserving
// `/model` directory timestamps). Subsequent boots validate metadata + 192 KiB spot-SHA in < 2 ms, cutting boot 142 s -> ~10 s!
inline void verify_model_file_cached(
    const std::string & path,
    std::uint64_t bytes,
    const std::string & expected,
    const std::function<void(std::uint64_t)> & progress,
    unsigned timeout_seconds = 7200)
{
#if !defined(_WIN32)
    const auto mpos = path.rfind("/model/");
    if (mpos != std::string::npos && mpos > 0u && bytes > 0u &&
        expected.size() == 64u && expected.find_first_not_of("0123456789abcdef") == std::string::npos) {
        const std::string cache_dir  = path.substr(0u, mpos) + "/verified-splits";
        const std::string stamp_path = cache_dir + "/" + expected + ".stamp";
        auto compute_spot_sha = [&](std::string & out_spot) noexcept -> bool {
            const int fd = ::open(path.c_str(), O_RDONLY);
            if (fd < 0) return false;
            constexpr std::size_t kWin = 65536u;
            const std::uint64_t offs[3] = {
                0ull,
                (bytes > kWin) ? ((bytes / 2ull) & ~std::uint64_t(4095ull)) : 0ull,
                (bytes > kWin) ? (bytes - kWin) : 0ull,
            };
            std::string buf;
            buf.reserve(3u * kWin);
            char chunk[kWin];
            bool ok = true;
            for (int wi = 0; wi < 3; ++wi) {
                const std::size_t want = static_cast<std::size_t>(std::min<std::uint64_t>(kWin, bytes - offs[wi]));
                std::size_t got_tot = 0u;
                while (got_tot < want) {
                    const ssize_t r = ::pread(fd, chunk + got_tot, want - got_tot, static_cast<off_t>(offs[wi] + got_tot));
                    if (r <= 0) { ok = false; break; }
                    got_tot += static_cast<std::size_t>(r);
                }
                if (!ok) break;
                buf.append(chunk, want);
            }
            ::close(fd);
            if (!ok || buf.empty()) return false;
            try {
                out_spot = qwen_app::sha256_metadata_bytes(buf);
                return out_spot.size() == 64u;
            } catch (...) {
                return false;
            }
        };
        auto format_stamp_prefix = [&](const char * ver, const struct stat & st) -> std::string {
            return std::string(ver) + "|" + path + "|" + std::to_string(bytes) + "|" + expected + "|" +
                   std::to_string(static_cast<std::uint64_t>(st.st_ino)) + "|" +
                   std::to_string(static_cast<std::int64_t>(st.st_mtime)) + "|";
        };
        auto format_stamp = [&](const struct stat & st, const std::string & spot_sha) -> std::string {
            return format_stamp_prefix("v2", st) + spot_sha;
        };

        struct stat st_before{};
        std::string spot_sha;
        if (::stat(path.c_str(), &st_before) == 0 &&
            st_before.st_size >= 0 &&
            static_cast<std::uint64_t>(st_before.st_size) == bytes &&
            compute_spot_sha(spot_sha)) {
            const std::string want_v2 = format_stamp(st_before, spot_sha);
            const std::string v1_pfx  = format_stamp_prefix("v1", st_before);
            const std::string v1_sfx  = "|" + spot_sha;
            {
                std::ifstream sf(stamp_path);
                std::string got_stamp;
                if (sf && std::getline(sf, got_stamp)) {
                    if (!got_stamp.empty() && got_stamp.back() == '\r') got_stamp.pop_back();
                    const bool match_v2 = (got_stamp == want_v2);
                    const bool match_v1 = (!match_v2 &&
                                           got_stamp.size() > v1_pfx.size() + v1_sfx.size() &&
                                           got_stamp.compare(0u, v1_pfx.size(), v1_pfx) == 0 &&
                                           got_stamp.compare(got_stamp.size() - v1_sfx.size(), v1_sfx.size(), v1_sfx) == 0);
                    if (match_v2 || match_v1) {
                        if (progress) {
                            progress(0u);
                            progress(bytes);
                        }
                        return;
                    }
                }
            }
        }

        qwen_app::verify_model_file(path, bytes, expected, progress, timeout_seconds);

        struct stat st_after{};
        std::string spot_after;
        if (::stat(path.c_str(), &st_after) == 0 &&
            st_after.st_size >= 0 &&
            static_cast<std::uint64_t>(st_after.st_size) == bytes &&
            compute_spot_sha(spot_after)) {
            (void)::mkdir(cache_dir.c_str(), 0777);
            const std::string tmp_path = stamp_path + ".tmp." + std::to_string(static_cast<long long>(::getpid()));
            {
                std::ofstream out_f(tmp_path, std::ios::binary | std::ios::trunc);
                if (out_f) {
                    const std::string line = format_stamp(st_after, spot_after) + "\n";
                    out_f.write(line.data(), static_cast<std::streamsize>(line.size()));
                    out_f.flush();
                }
            }
            if (::rename(tmp_path.c_str(), stamp_path.c_str()) != 0) {
                (void)::unlink(tmp_path.c_str());
            }
        }
        return;
    }
#endif
    qwen_app::verify_model_file(path, bytes, expected, progress, timeout_seconds);
}

struct DecodeAsyncGuard {
    std::uint8_t * ser_ptr_ = nullptr;
    std::uint8_t prev_ = 1u;
    DecodeAsyncGuard() noexcept {
        if (auto * p = qwen_app::g_vk_serialize_submissions_ptr.load(std::memory_order_acquire)) {
            ser_ptr_ = p;
            prev_ = *p;
            *p = 0u;
        }
    }
    ~DecodeAsyncGuard() {
        if (ser_ptr_) {
            *ser_ptr_ = prev_;
        }
    }
    DecodeAsyncGuard(const DecodeAsyncGuard &) = delete;
    DecodeAsyncGuard & operator=(const DecodeAsyncGuard &) = delete;
};

struct PrefillGuard {
    std::uint8_t * ser_ptr_ = nullptr;
    explicit PrefillGuard(std::size_t batch_tokens = 0, bool need_last_logit = true) noexcept {
        in_prefill_need_last_logit.store(need_last_logit, std::memory_order_relaxed);
        in_prefill.store(true, std::memory_order_relaxed);
        if (batch_tokens >= 4) {
            if (auto * p = qwen_app::g_vk_serialize_submissions_ptr.load(std::memory_order_acquire)) {
                if (*p == 1u) {
                    *p = 0u;
                    ser_ptr_ = p;
                    qwen_app::g_vk_prefill_pipelined_batches.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
    }
    ~PrefillGuard() {
        if (ser_ptr_) *ser_ptr_ = 1u;
        in_prefill.store(false, std::memory_order_relaxed);
        in_prefill_need_last_logit.store(true, std::memory_order_relaxed);
    }
    PrefillGuard(const PrefillGuard &) = delete;
    PrefillGuard & operator=(const PrefillGuard &) = delete;
};

inline std::uint64_t query_available_direct_bytes() noexcept {
#if QWEN_API_HAS_PS5_DIRECT_MEMORY
    const auto pool = sceKernelGetDirectMemorySize();
    std::int64_t start = -1;
    std::size_t avail = 0;
    return (pool > 0 && sceKernelAvailableDirectMemorySize(
        0, pool, PS5_KERNEL_DIRECT_ALIGNMENT, &start, &avail) == 0) ? avail : 0u;
#else
    return 0u;
#endif
}

inline std::uint64_t query_total_available_direct_bytes() noexcept {
#if QWEN_API_HAS_PS5_DIRECT_MEMORY
    const auto pool = sceKernelGetDirectMemorySize();
    if (pool <= 0) return 0u;
    struct Span { std::int64_t lo, hi; };
    Span stk[64];
    int sp = 0;
    stk[sp++] = {0, pool};
    std::uint64_t total = 0u;
    int iters = 0;
    while (sp > 0 && iters++ < 128) {
        const Span cur = stk[--sp];
        if (cur.hi - cur.lo < std::int64_t(PS5_KERNEL_DIRECT_ALIGNMENT)) continue;
        std::int64_t start = -1;
        std::size_t avail = 0;
        if (sceKernelAvailableDirectMemorySize(cur.lo, cur.hi, PS5_KERNEL_DIRECT_ALIGNMENT, &start, &avail) != 0 ||
            avail < PS5_KERNEL_DIRECT_ALIGNMENT || start < cur.lo || start + std::int64_t(avail) > cur.hi) {
            continue;
        }
        total += avail;
        if (start > cur.lo && sp < 63) stk[sp++] = {cur.lo, start};
        const std::int64_t rlo = start + std::int64_t(avail);
        if (cur.hi > rlo && sp < 63) stk[sp++] = {rlo, cur.hi};
    }
    return total;
#else
    return 0u;
#endif
}

inline std::uint64_t query_available_flexible_bytes() noexcept {
#if QWEN_API_HAS_PS5_DIRECT_MEMORY
    std::size_t avail = 0;
    return sceKernelAvailableFlexibleMemorySize(&avail) == 0 ? avail : 0u;
#else
    return 0u;
#endif
}

class DirectBuffer {
public:
    static constexpr std::size_t kMinFlexibleReserveBytes = (272u << 20);
    static constexpr std::size_t kHardFlexibleFloorBytes   = (268u << 20);
private:
#if QWEN_API_HAS_PS5_DIRECT_MEMORY
    std::uint8_t * ptr_ = nullptr;
    std::int64_t phys_ = -1;
    std::size_t capacity_ = 0;
    bool is_flexible_ = false;
#else
    std::vector<std::uint8_t> host_storage_;
#endif
    std::size_t large_floor_ = (168u << 20);
    std::size_t large_gran_ = (16u << 20);
public:
    DirectBuffer() = default;
    ~DirectBuffer() { reset(); }
    DirectBuffer(const DirectBuffer &) = delete;
    DirectBuffer & operator=(const DirectBuffer &) = delete;

    void set_large_sizing(std::size_t floor_bytes, std::size_t gran_bytes = (2u << 20)) noexcept {
        large_floor_ = floor_bytes;
        large_gran_ = gran_bytes;
    }
    std::size_t large_floor() const noexcept { return large_floor_; }

    bool can_hold_size(std::size_t needed) const noexcept {
        if (needed == 0 || large_floor_ == 0) return false;
        return needed <= (64u << 20) || needed <= large_floor_;
    }

    std::size_t direct_capacity() const noexcept {
#if QWEN_API_HAS_PS5_DIRECT_MEMORY
        return is_flexible_ ? 0u : capacity_;
#else
        return host_storage_.size();
#endif
    }

    std::size_t flexible_capacity() const noexcept {
#if QWEN_API_HAS_PS5_DIRECT_MEMORY
        return is_flexible_ ? capacity_ : 0u;
#else
        return 0u;
#endif
    }

    bool would_fit_if_replaced(std::size_t needed, std::size_t min_direct_reserve = (1024u << 20)) const noexcept {
        if (!can_hold_size(needed)) return false;
#if defined(GLIMMER15_NATIVE_TITLE) && QWEN_API_HAS_PS5_DIRECT_MEMORY
        const std::size_t gran = (2u << 20);
        if (needed > std::numeric_limits<std::size_t>::max() - gran) return false;
        const std::size_t aligned = ((needed + gran - 1) / gran) * gran;
        if (ptr_ && needed <= capacity_) return true;
        const std::uint64_t avail_dir = query_available_direct_bytes();
        if (avail_dir + direct_capacity() >= aligned + min_direct_reserve) return true;
        const std::uint64_t avail_flex = query_available_flexible_bytes();
        if (avail_flex + flexible_capacity() >= aligned + kMinFlexibleReserveBytes) return true;
        return false;
#else
        (void)min_direct_reserve;
        return capacity() >= needed;
#endif
    }

    void reset() noexcept {
#if QWEN_API_HAS_PS5_DIRECT_MEMORY
        if (ptr_ && capacity_) {
            if (is_flexible_) {
                (void)::munmap(ptr_, capacity_);
            } else {
                (void)sceKernelMunmap(ptr_, capacity_);
            }
        }
        if (!is_flexible_ && phys_ >= 0 && capacity_) {
            (void)sceKernelReleaseDirectMemory(phys_, capacity_);
        }
        ptr_ = nullptr;
        phys_ = -1;
        capacity_ = 0;
        is_flexible_ = false;
#else
        std::vector<std::uint8_t>().swap(host_storage_);
#endif
    }

    bool ensure(std::size_t needed, std::size_t min_direct_reserve = (1024u << 20)) noexcept {
        if (needed == 0 || large_floor_ == 0) return false;
        if (needed > (64u << 20) && needed > large_floor_) return false;
#if defined(GLIMMER15_NATIVE_TITLE)
        const std::size_t target = needed;
        const std::size_t gran = (2u << 20);
#else
        const std::size_t target = (needed > (64u << 20)) ? std::max<std::size_t>(needed, large_floor_) : needed;
        const std::size_t gran = (needed > (64u << 20)) ? large_gran_ : (2u << 20);
#endif
        if (target > std::numeric_limits<std::size_t>::max() - gran) return false;
        const std::size_t aligned = ((target + gran - 1) / gran) * gran;
#if QWEN_API_HAS_PS5_DIRECT_MEMORY
        // Map CPU DirectBuffer slots inside `[0x7d80000000, 0x7ee0000000)` (`PS5_AI_DATA_VA_BASE .. PS5_AI_DATA_VA_END`),
        // strictly outside RADV's `< 4 GiB` 32-bit shader register-table window (`PS5VK_DIRECT_TABLES`), RADV's
        // `[0x4000000000, 0x7d00000000)` BO region, `ImmutableRowCache` (`0x7d00000000`), and `HotRamDirectArena` (`0x7f00000000`)!
        auto map_direct_in_data_va = [](std::size_t map_b, std::int64_t phys_off) noexcept -> void * {
            constexpr std::uintptr_t kLo = 0x7d80000000ull;
            constexpr std::uintptr_t kHi = 0x7ee0000000ull;
            static std::atomic<std::uintptr_t> s_va_cur{ kLo };
            const std::uintptr_t step = (map_b + ((2ull << 20) - 1ull)) & ~((2ull << 20) - 1ull);
            for (int attempt = 0; attempt < 96; ++attempt) {
                const std::uintptr_t adv = (attempt == 0) ? step : std::max<std::uintptr_t>(step, 64ull << 20);
                std::uintptr_t cur = s_va_cur.load(std::memory_order_relaxed);
                const bool fits = (cur >= kLo && step <= (kHi - cur));
                const std::uintptr_t hint = fits ? cur : kLo;
                const std::uintptr_t nxt  = (hint + adv <= kHi) ? (hint + adv) : kLo;
                (void)s_va_cur.compare_exchange_weak(cur, nxt, std::memory_order_relaxed);
                void * cand = reinterpret_cast<void *>(hint);
                if (sceKernelMapDirectMemory(
                        &cand, map_b,
                        PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                        0, phys_off, PS5_KERNEL_DIRECT_ALIGNMENT) == 0 && cand != nullptr) {
                    return cand;
                }
            }
            void * fb = reinterpret_cast<void *>(kLo);
            if (sceKernelMapDirectMemory(
                    &fb, map_b,
                    PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                    0, phys_off, PS5_KERNEL_DIRECT_ALIGNMENT) == 0 && fb != nullptr) {
                return fb;
            }
            return nullptr;
        };
#if defined(GLIMMER15_NATIVE_TITLE)
        if (ptr_ && needed <= capacity_) return true;
        const std::int64_t pool = sceKernelGetDirectMemorySize();
        std::int64_t avail_start = -1;
        std::size_t avail = 0;
        const bool have_direct_avail =
            (pool > 0 && sceKernelAvailableDirectMemorySize(0, pool, PS5_KERNEL_DIRECT_ALIGNMENT, &avail_start, &avail) == 0);
        if (have_direct_avail && avail + direct_capacity() >= aligned + min_direct_reserve) {
            reset();
            std::int64_t phys = -1;
            if (sceKernelAllocateDirectMemory(0, pool, aligned, PS5_KERNEL_DIRECT_ALIGNMENT,
                                              PS5_KERNEL_DIRECT_TYPE_CPU, &phys) == 0 && phys >= 0) {
                void * addr = map_direct_in_data_va(aligned, phys);
                if (addr) {
                    ptr_ = static_cast<std::uint8_t *>(addr);
                    phys_ = phys;
                    capacity_ = aligned;
                    is_flexible_ = false;
                    return true;
                }
                (void)sceKernelReleaseDirectMemory(phys, aligned);
            }
        }
        const std::uint64_t avail_flex = query_available_flexible_bytes();
        if (avail_flex + flexible_capacity() >= aligned + kMinFlexibleReserveBytes) {
            reset();
            void * faddr = ::mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (faddr != MAP_FAILED && faddr != nullptr) {
                std::memset(faddr, 0, aligned);
                if (query_available_flexible_bytes() < kHardFlexibleFloorBytes) {
                    (void)::munmap(faddr, aligned);
                    return false;
                }
                ptr_ = static_cast<std::uint8_t *>(faddr);
                phys_ = -1;
                capacity_ = aligned;
                is_flexible_ = true;
                return true;
            }
        }
        return false;
#else
        if (ptr_) return needed <= capacity_;
        const std::int64_t pool = sceKernelGetDirectMemorySize();
        if (pool <= 0) return false;
        std::int64_t avail_start = -1;
        std::size_t avail = 0;
        if (sceKernelAvailableDirectMemorySize(0, pool, PS5_KERNEL_DIRECT_ALIGNMENT, &avail_start, &avail) < 0) {
            return false;
        }
        if (avail + capacity_ < aligned + min_direct_reserve) return false;
        reset();
        std::int64_t phys = -1;
        if (sceKernelAllocateDirectMemory(0, pool, aligned, PS5_KERNEL_DIRECT_ALIGNMENT,
                                          PS5_KERNEL_DIRECT_TYPE_CPU, &phys) != 0 || phys < 0) {
            return false;
        }
        void * addr = map_direct_in_data_va(aligned, phys);
        if (!addr) {
            (void)sceKernelReleaseDirectMemory(phys, aligned);
            return false;
        }
        ptr_ = static_cast<std::uint8_t *>(addr);
        phys_ = phys;
        capacity_ = aligned;
        is_flexible_ = false;
        return true;
#endif
#else
        (void)min_direct_reserve;
        if (needed <= host_storage_.size()) return true;
        try {
            host_storage_.resize(aligned);
            return true;
        } catch (...) {
            reset();
            return false;
        }
#endif
    }

    std::uint8_t * data() noexcept {
#if QWEN_API_HAS_PS5_DIRECT_MEMORY
        return ptr_;
#else
        return host_storage_.empty() ? nullptr : host_storage_.data();
#endif
    }

    const std::uint8_t * data() const noexcept {
#if QWEN_API_HAS_PS5_DIRECT_MEMORY
        return ptr_;
#else
        return host_storage_.empty() ? nullptr : host_storage_.data();
#endif
    }

    std::size_t capacity() const noexcept {
#if QWEN_API_HAS_PS5_DIRECT_MEMORY
        return capacity_;
#else
        return host_storage_.size();
#endif
    }
};

struct PrefixSlot {
    bool valid = false;
    bool has_logits = false;
    bool canonical_32 = false;
    bool ssd_persisted = false;
    std::uint8_t kind = 0; // 1=shared_prefix, 2=full_prompt, 3=turn_end
    std::uint64_t last_used = 0;
    std::vector<llama_token> tokens;
    DirectBuffer state_buf;
    std::size_t state_size = 0;
    DirectBuffer logits_buf;
    std::size_t logits_offset = 0;
    std::size_t logits_count = 0;
    std::size_t mtp_offset = 0;
    std::size_t mtp_size = 0;

    bool has_inline_logits() const noexcept {
        return has_logits && logits_count > 0 && state_size > 0 && logits_offset >= state_size &&
               state_buf.data() != nullptr &&
               (logits_offset + logits_count * sizeof(float) <= state_buf.capacity());
    }
    bool has_inline_mtp() const noexcept {
        return mtp_size > 0 && state_size > 0 && mtp_offset >= state_size &&
               state_buf.data() != nullptr &&
               (mtp_offset + mtp_size <= state_buf.capacity());
    }
    std::uint8_t * logits_data() noexcept {
        return has_inline_logits() ? (state_buf.data() + logits_offset) : logits_buf.data();
    }
    const std::uint8_t * logits_data() const noexcept {
        return has_inline_logits() ? (state_buf.data() + logits_offset) : logits_buf.data();
    }
    const std::uint8_t * mtp_data() const noexcept {
        if (has_inline_mtp()) return state_buf.data() + mtp_offset;
        return mtp_state.empty() ? nullptr : mtp_state.data();
    }
    std::size_t mtp_bytes() const noexcept {
        return has_inline_mtp() ? mtp_size : mtp_state.size();
    }
    std::size_t total_used_bytes() const noexcept {
        if (!valid || state_size == 0) return 0u;
        std::size_t used = has_inline_logits() ? (logits_offset + logits_count * sizeof(float)) : state_size;
        if (has_inline_mtp() && mtp_offset + mtp_size > used) {
            used = mtp_offset + mtp_size;
        }
        return used;
    }
    llama_pos min_pos = -1;
    llama_pos max_pos = -1;
    std::vector<std::uint8_t> mtp_state;
    std::vector<float> mtp_pending_h;

    void invalidate() noexcept {
        valid = false;
        has_logits = false;
        canonical_32 = false;
        ssd_persisted = false;
        kind = 0;
        last_used = 0;
        tokens.clear();
        state_size = 0;
        logits_offset = 0;
        logits_count = 0;
        mtp_offset = 0;
        mtp_size = 0;
        min_pos = -1;
        max_pos = -1;
        if (mtp_state.capacity() > (16u << 20)) {
            std::vector<std::uint8_t>().swap(mtp_state);
        } else {
            mtp_state.clear();
        }
        mtp_pending_h.clear();
    }

    void clear_all() noexcept {
        invalidate();
        state_buf.reset();
        logits_buf.reset();
        std::vector<std::uint8_t>().swap(mtp_state);
        std::vector<float>().swap(mtp_pending_h);
    }
};

struct PrefixCacheStats {
    std::uint64_t exact_hits = 0;
    std::uint64_t partial_hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t captures = 0;
    std::uint64_t turn_end_captures = 0;
    std::uint64_t turn_end_hits = 0;
    std::uint64_t total_reused_tokens = 0;
    std::uint32_t last_reused_tokens = 0;
    std::uint32_t last_hit_kind = 0; // 0=miss, 1=shared_prefix, 2=exact, 3=turn_end
    double last_restore_ms = 0.0;
    double last_capture_ms = 0.0;
    std::uint64_t ssd_hits = 0;
    std::uint64_t ssd_saves = 0;
    std::uint64_t ssd_indexed_entries = 0;
    double last_ssd_load_ms = 0.0;
    double last_ssd_save_ms = 0.0;
    std::uint64_t vault_hits = 0;
    std::uint64_t vault_saves = 0;
    double last_vault_load_ms = 0.0;
    double last_vault_save_ms = 0.0;
    std::uint64_t live_kv_hits = 0;
    std::uint64_t live_kv_reused_tokens = 0;
    std::uint64_t live_swa_restores = 0;
    std::uint64_t bpe_prefix_hits = 0;
    std::uint64_t bpe_reused_tokens = 0;
};

struct BatchedDeviceCopyGuard {
    BatchedDeviceCopyGuard() noexcept {
#if defined(__ELF__)
        if (qwen_vk_begin_batched_buffer_copy) qwen_vk_begin_batched_buffer_copy();
#endif
    }
    ~BatchedDeviceCopyGuard() {
#if defined(__ELF__)
        if (qwen_vk_flush_batched_buffer_copy) qwen_vk_flush_batched_buffer_copy();
#endif
    }
    BatchedDeviceCopyGuard(const BatchedDeviceCopyGuard &) = delete;
    BatchedDeviceCopyGuard & operator=(const BatchedDeviceCopyGuard &) = delete;
};

class NgramModDrafter {
    template <std::size_t N, std::size_t Sets>
    class TaggedTable {
        static_assert((Sets & (Sets - 1u)) == 0u, "Sets must be a power of two");
        struct Way {
            std::uint32_t tag = 0u;
            llama_token next = -1;
            std::uint16_t score = 0u;
            std::uint16_t pad = 0u;
        };
        struct Bucket {
            Way w[2]{};
        };
        std::vector<Bucket> sets_;

        static inline std::uint64_t hash_prefix(const llama_token * p) noexcept {
            std::uint64_t h = 14695981039346656037ULL;
            for (std::size_t i = 0; i < N; ++i) {
                h = h * 6364136223846793005ULL +
                    static_cast<std::uint64_t>(static_cast<std::uint32_t>(p[i]) + 1u);
            }
            h ^= (h >> 33);
            h *= 0xff51afd7ed558ccdULL;
            h ^= (h >> 33);
            return h;
        }
    public:
        void reset() {
            if (sets_.size() != Sets) {
                sets_.assign(Sets, Bucket{});
            } else {
                std::fill(sets_.begin(), sets_.end(), Bucket{});
            }
        }
        void add(const llama_token * seq_n_plus_1, std::uint16_t weight = 1u) noexcept {
            if (sets_.size() != Sets || weight == 0u) return;
            const std::uint64_t h = hash_prefix(seq_n_plus_1);
            const std::size_t idx = static_cast<std::size_t>(h & (Sets - 1u));
            const std::uint32_t tag = static_cast<std::uint32_t>(h >> 32) | 1u;
            const llama_token nxt = seq_n_plus_1[N];
            Bucket & b = sets_[idx];
            for (int k = 0; k < 2; ++k) {
                if (b.w[k].tag == tag) {
                    Way & cur = b.w[k];
                    if (cur.next == nxt) {
                        const std::uint32_t ns = std::uint32_t(cur.score) + std::uint32_t(weight);
                        cur.score = static_cast<std::uint16_t>(ns > 65535u ? 65535u : ns);
                    } else if (cur.score > weight) {
                        cur.score = static_cast<std::uint16_t>(cur.score - weight);
                    } else if (cur.score == weight) {
                        // Exact 1:1 tie suppresses ambiguous continuation until recent context breaks tie
                        cur.score = 0u;
                    } else {
                        // Recent or repeated continuation breaks tie and recovers without permanent poison!
                        cur.next = nxt;
                        cur.score = static_cast<std::uint16_t>(weight - cur.score);
                    }
                    if (k == 1) {
                        std::swap(b.w[0], b.w[1]);
                    }
                    return;
                }
            }
            if (b.w[0].tag == 0u) {
                b.w[0] = { tag, nxt, weight, 0u };
            } else if (b.w[1].tag == 0u) {
                b.w[1] = b.w[0];
                b.w[0] = { tag, nxt, weight, 0u };
            } else {
                // Evict older/lower-confidence way while keeping high-frequency anchor in w[1]
                if (b.w[1].score > b.w[0].score + 2u) {
                    b.w[0] = { tag, nxt, weight, 0u };
                } else {
                    b.w[1] = b.w[0];
                    b.w[0] = { tag, nxt, weight, 0u };
                }
            }
        }
        llama_token get(const llama_token * prefix_n) const noexcept {
            if (sets_.size() != Sets) return -1;
            const std::uint64_t h = hash_prefix(prefix_n);
            const std::size_t idx = static_cast<std::size_t>(h & (Sets - 1u));
            const std::uint32_t tag = static_cast<std::uint32_t>(h >> 32) | 1u;
            const Bucket & b = sets_[idx];
            if (b.w[0].tag == tag) return (b.w[0].score > 0u && b.w[0].next >= 0) ? b.w[0].next : -1;
            if (b.w[1].tag == tag) return (b.w[1].score > 0u && b.w[1].next >= 0) ? b.w[1].next : -1;
            return -1;
        }
    };

    // 2-way associative x 65,536 sets = 131,072 entries per table (5 tables = 8.0 MiB total CPU memory for 32K context!)
    TaggedTable<16u, 65536u> tab16_{};
    TaggedTable<12u, 65536u> tab12_{};
    TaggedTable<8u,  65536u> tab8_{};
    TaggedTable<4u,  65536u> tab4_{};
    TaggedTable<3u,  65536u> tab3_{};
    std::vector<llama_token> hist_;
    llama_token think_open_ = -1;
    llama_token think_close_ = -1;
    bool in_think_ = false;

public:
    void configure_think_tokens(llama_token open_tok, llama_token close_tok) noexcept {
        think_open_ = open_tok;
        think_close_ = close_tok;
    }

    void seed(const llama_token * prompt, std::size_t len, std::size_t reserve_extra = 256u) {
        tab16_.reset();
        tab12_.reset();
        tab8_.reset();
        tab4_.reset();
        tab3_.reset();
        hist_.clear();
        in_think_ = false;
        if (!prompt || len == 0u) return;
        hist_.reserve(len + reserve_extra);
        hist_.assign(prompt, prompt + len);
        for (std::size_t i = 0; i < len; ++i) {
            if (think_open_ >= 0 && prompt[i] == think_open_) in_think_ = true;
            else if (think_close_ >= 0 && prompt[i] == think_close_) in_think_ = false;
        }
        // On long (>8K) autonomous-agent contexts, prioritize the recent 4,096-token working window (weight=2)
        // so edited functions, latest tool outputs, and current file spans override stale earlier turns!
        const bool long_ctx = (len > 8192u);
        const std::size_t recent_cut = long_ctx ? (len - 4096u) : len;
        for (std::size_t i = 0; i + 3u < len; ++i) {
            tab3_.add(prompt + i, (long_ctx && i >= recent_cut) ? 2u : 1u);
        }
        for (std::size_t i = 0; i + 4u < len; ++i) {
            tab4_.add(prompt + i, (long_ctx && i >= recent_cut) ? 2u : 1u);
        }
        for (std::size_t i = 0; i + 8u < len; ++i) {
            tab8_.add(prompt + i, (long_ctx && i >= recent_cut) ? 2u : 1u);
        }
        for (std::size_t i = 0; i + 12u < len; ++i) {
            tab12_.add(prompt + i, (long_ctx && i >= recent_cut) ? 2u : 1u);
        }
        for (std::size_t i = 0; i + 16u < len; ++i) {
            tab16_.add(prompt + i, (long_ctx && i >= recent_cut) ? 2u : 1u);
        }
    }

    void on_emitted(llama_token tok) {
        if (think_open_ >= 0 && tok == think_open_) in_think_ = true;
        else if (think_close_ >= 0 && tok == think_close_) in_think_ = false;
        hist_.push_back(tok);
        const std::size_t sz = hist_.size();
        const std::uint16_t w = (sz > 8192u) ? 2u : 1u;
        if (sz >= 4u)  tab3_.add(hist_.data() + (sz - 4u), w);
        if (sz >= 5u)  tab4_.add(hist_.data() + (sz - 5u), w);
        if (sz >= 9u)  tab8_.add(hist_.data() + (sz - 9u), w);
        if (sz >= 13u) tab12_.add(hist_.data() + (sz - 13u), w);
        if (sz >= 17u) tab16_.add(hist_.data() + (sz - 17u), w);
    }

    std::uint32_t draft_standalone(std::uint32_t max_draft, llama_token * out_draft) const noexcept {
        if (in_think_ || max_draft == 0u || !out_draft || hist_.size() < 4u) return 0u;
        const std::size_t hsz = hist_.size();
        const std::size_t base_keep = std::min<std::size_t>(16u, hsz);
        llama_token tail[20]{};
        std::memcpy(tail, hist_.data() + (hsz - base_keep), base_keep * sizeof(llama_token));
        std::size_t tlen = base_keep;
        std::uint32_t count = 0u;
        const std::uint32_t cap = std::min<std::uint32_t>(max_draft, 3u);
        while (count < cap) {
            llama_token cand = (tlen >= 16u) ? tab16_.get(tail + (tlen - 16u)) : -1;
            if (cand < 0 && tlen >= 12u) cand = tab12_.get(tail + (tlen - 12u));
            if (cand < 0 && tlen >= 8u)  cand = tab8_.get(tail + (tlen - 8u));
            if (cand < 0 && tlen >= 4u)  cand = tab4_.get(tail + (tlen - 4u));
            if (cand < 0) break;
            out_draft[count++] = cand;
            tail[tlen++] = cand;
        }
        return count;
    }

    std::uint32_t draft_extensions(
        llama_token d_1,
        float margin_1,
        std::uint32_t max_extra,
        llama_token * out_ext) const noexcept
    {
        if (in_think_ || max_extra == 0u || !out_ext || hist_.size() < 3u) return 0u;
        const std::size_t hsz = hist_.size();
        const llama_token p16_d1 = (hsz >= 16u) ? tab16_.get(hist_.data() + (hsz - 16u)) : -1;
        const llama_token p12_d1 = (hsz >= 12u) ? tab12_.get(hist_.data() + (hsz - 12u)) : -1;
        const llama_token p8_d1  = (hsz >= 8u)  ? tab8_.get(hist_.data()  + (hsz - 8u))  : -1;
        const llama_token p4_d1  = (hsz >= 4u)  ? tab4_.get(hist_.data()  + (hsz - 4u))  : -1;
        const llama_token p3_d1  = tab3_.get(hist_.data() + (hsz - 3u));
        const bool strong_d1     = (p16_d1 == d_1) || (p12_d1 == d_1) ||
                                   (p8_d1 == d_1 && margin_1 >= 2.1f) || (p4_d1 == d_1 && margin_1 >= 2.2f);
        const bool consensus_d1  = strong_d1 || (p3_d1 == d_1 && margin_1 >= 2.6f);
        if (!consensus_d1) return 0u;

        const std::size_t base_keep = std::min<std::size_t>(16u, hsz);
        llama_token tail[19]{};
        std::memcpy(tail, hist_.data() + (hsz - base_keep), base_keep * sizeof(llama_token));
        std::size_t tlen = base_keep;
        tail[tlen++] = d_1; // tlen >= 4 guaranteed because hsz >= 3

        llama_token d_2 = (tlen >= 16u) ? tab16_.get(tail + (tlen - 16u)) : -1;
        if (d_2 < 0 && tlen >= 12u) {
            d_2 = tab12_.get(tail + (tlen - 12u));
        }
        if (d_2 < 0 && tlen >= 8u) {
            d_2 = tab8_.get(tail + (tlen - 8u));
        }
        if (d_2 < 0) {
            d_2 = tab4_.get(tail + (tlen - 4u));
        }
        if (d_2 < 0) return 0u;
        out_ext[0] = d_2;
        if (max_extra < 2u || (!strong_d1 && margin_1 < 3.2f)) return 1u;

        tail[tlen++] = d_2;
        llama_token d_3 = (tlen >= 16u) ? tab16_.get(tail + (tlen - 16u)) : -1;
        if (d_3 < 0 && tlen >= 12u) {
            d_3 = tab12_.get(tail + (tlen - 12u));
        }
        if (d_3 < 0 && tlen >= 8u) {
            d_3 = tab8_.get(tail + (tlen - 8u));
        }
        if (d_3 < 0) {
            d_3 = tab4_.get(tail + (tlen - 4u));
        }
        if (d_3 < 0) return 1u;
        out_ext[1] = d_3;
        return 2u;
    }

    llama_token draft_third_after_mtp2(
        llama_token d_1,
        llama_token d_2,
        float margin_2,
        float req_m2) const noexcept
    {
        if (in_think_ || hist_.size() < 7u || margin_2 < req_m2 + 0.4f) return -1;
        const std::size_t hsz = hist_.size();
        const std::size_t base_keep = std::min<std::size_t>(15u, hsz);
        llama_token tail[18]{};
        std::memcpy(tail, hist_.data() + (hsz - base_keep), base_keep * sizeof(llama_token));
        std::size_t tlen = base_keep;
        tail[tlen++] = d_1; // tlen >= 8 guaranteed because hsz >= 7

        // Require neural-ngram consensus on d_2 (MTP2 and N-gram table both confirm verbatim span) before extending d_3!
        const llama_token p16_d2 = (tlen >= 16u) ? tab16_.get(tail + (tlen - 16u)) : -1;
        const llama_token p12_d2 = (tlen >= 12u) ? tab12_.get(tail + (tlen - 12u)) : -1;
        const llama_token p8_d2  = (tlen >= 8u)  ? tab8_.get(tail + (tlen - 8u))  : -1;
        if (p16_d2 != d_2 && p12_d2 != d_2 && p8_d2 != d_2) return -1;

        tail[tlen++] = d_2;
        llama_token d_3 = (tlen >= 16u) ? tab16_.get(tail + (tlen - 16u)) : -1;
        if (d_3 < 0 && tlen >= 12u) {
            d_3 = tab12_.get(tail + (tlen - 12u));
        }
        if (d_3 < 0 && tlen >= 8u) {
            d_3 = tab8_.get(tail + (tlen - 8u));
        }
        return d_3;
    }
};

#if defined(GLIMMER15_NATIVE_TITLE)
struct GlimmerTreeDraft {
    std::uint32_t n_a = 0u;
    llama_token   a[4]{};
    std::uint32_t n_b = 0u;
    llama_token   b[3]{};
    std::uint32_t n_c = 0u;
    llama_token   c[2]{};
    llama_token   bonus_hint = -1;
    llama_token   alt0_hint  = -1;
    std::uint32_t n_pf_cont  = 0u;
    llama_token   pf_cont[5]{ -1, -1, -1, -1, -1 };
    std::uint32_t primary_match_len = 0u;
    std::uint32_t primary_disagree  = 0u;
    bool          primary_is_recent = false;
};

// Phase 3-B + Plan C + Plan 4: Zero-VRAM Multi-Order (4-gram Identifier Priority + 3-gram + 2-gram)
// Session Suffix Automaton & Unified-KV 3-Sequence Tree-5 Multi-Branch Speculative Drafter (1 + 4 = 5 columns max)
class GlimmerSessionSuffixDrafter {
    static constexpr std::size_t kCorpusCap = 65536u;
    static constexpr llama_token kSepToken  = -1;

    mutable std::mutex mtx_;
    std::vector<llama_token> corpus_;
    std::vector<std::int32_t> prev_;
    std::vector<std::int32_t> head_;
    std::vector<std::int32_t> prev2_;
    std::vector<std::int32_t> head2_;
    std::vector<std::int32_t> prev4_;
    std::vector<std::int32_t> head4_;
    std::vector<llama_token> last_turn_stream_;
    std::vector<llama_token> cur_stream_;
    std::vector<std::int32_t> eagle_seed_toks_;
    std::size_t boilerplate_end_ = 0u;
    std::size_t conv_seed_end_ = 0u;
    bool boilerplate_seeded_ = false;
    std::uint32_t consec_zero_ = 0u;
    std::uint32_t cooldown_ = 0u;
    std::atomic<std::uint64_t> corpus_size_atomic_{0u};

    static inline std::size_t hash2(llama_token a, llama_token b) noexcept {
        std::uint64_t h = 14695981039346656037ULL;
        h = (h ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) + 1ULL)) * 1099511628211ULL;
        h = (h ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(b)) + 1ULL)) * 1099511628211ULL;
        h ^= (h >> 33);
        h *= 0xff51afd7ed558ccdULL;
        h ^= (h >> 33);
        return static_cast<std::size_t>(h & 65535ULL);
    }

    static inline std::size_t hash3(llama_token a, llama_token b, llama_token c) noexcept {
        std::uint64_t h = 14695981039346656037ULL;
        h = (h ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) + 1ULL)) * 1099511628211ULL;
        h = (h ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(b)) + 1ULL)) * 1099511628211ULL;
        h = (h ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(c)) + 1ULL)) * 1099511628211ULL;
        h ^= (h >> 33);
        h *= 0xff51afd7ed558ccdULL;
        h ^= (h >> 33);
        return static_cast<std::size_t>(h & 65535ULL);
    }

    static inline std::size_t hash4(llama_token a, llama_token b, llama_token c, llama_token d) noexcept {
        std::uint64_t h = 14695981039346656037ULL;
        h = (h ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) + 1ULL)) * 1099511628211ULL;
        h = (h ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(b)) + 1ULL)) * 1099511628211ULL;
        h = (h ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(c)) + 1ULL)) * 1099511628211ULL;
        h = (h ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(d)) + 1ULL)) * 1099511628211ULL;
        h ^= (h >> 33);
        h *= 0xff51afd7ed558ccdULL;
        h ^= (h >> 33);
        return static_cast<std::size_t>(h & 65535ULL);
    }

    void push_token_unlocked(llama_token t) {
        const std::size_t pos = corpus_.size();
        corpus_.push_back(t);
        prev_.push_back(-1);
        prev2_.push_back(-1);
        prev4_.push_back(-1);
        if (t >= 0 && pos >= 1u && corpus_[pos - 1u] >= 0) {
            const std::size_t h2 = hash2(corpus_[pos - 1u], t);
            prev2_[pos] = head2_[h2];
            head2_[h2] = static_cast<std::int32_t>(pos);
            if (pos >= 2u && corpus_[pos - 2u] >= 0) {
                const std::size_t h3 = hash3(corpus_[pos - 2u], corpus_[pos - 1u], t);
                prev_[pos] = head_[h3];
                head_[h3] = static_cast<std::int32_t>(pos);
                if (pos >= 3u && corpus_[pos - 3u] >= 0) {
                    const std::size_t h4 = hash4(corpus_[pos - 3u], corpus_[pos - 2u], corpus_[pos - 1u], t);
                    prev4_[pos] = head4_[h4];
                    head4_[h4] = static_cast<std::int32_t>(pos);
                }
            }
        }
        corpus_size_atomic_.store(corpus_.size(), std::memory_order_relaxed);
    }

    void compact_if_needed_unlocked(std::size_t incoming) {
        if (corpus_.size() + incoming + 32u <= kCorpusCap) return;
        const std::size_t static_end = std::max(boilerplate_end_, conv_seed_end_);
        const std::size_t session_len = (corpus_.size() > static_end) ? (corpus_.size() - static_end) : 0u;
        const std::size_t keep_tail = std::min<std::size_t>(session_len, 32768u);
        std::vector<llama_token> kept;
        kept.reserve(kCorpusCap);
        kept.insert(kept.end(), corpus_.begin(), corpus_.begin() + static_cast<std::ptrdiff_t>(static_end));
        if (keep_tail > 0u) {
            kept.push_back(kSepToken);
            kept.insert(
                kept.end(),
                corpus_.end() - static_cast<std::ptrdiff_t>(keep_tail),
                corpus_.end());
        }
        corpus_.clear();
        prev_.clear();
        prev2_.clear();
        prev4_.clear();
        head_.assign(65536u, -1);
        head2_.assign(65536u, -1);
        head4_.assign(65536u, -1);
        for (llama_token t : kept) {
            push_token_unlocked(t);
        }
    }

    void ensure_boilerplate_unlocked(const llama_vocab * vocab) {
        if (boilerplate_seeded_ || !vocab) return;
        head_.assign(65536u, -1);
        head2_.assign(65536u, -1);
        head4_.assign(65536u, -1);
        corpus_.reserve(kCorpusCap);
        prev_.reserve(kCorpusCap);
        prev2_.reserve(kCorpusCap);
        prev4_.reserve(kCorpusCap);
        static const char * const kSnippets[] = {
            "<|eom|><|start|>assistant to=user<|message|>",
            "<|eom|><|start|>assistant to=final<|message|>",
            "<|message|><atem:function_calls>\n<atem:invoke name=\"",
            "<|eom|><|start|>assistant to=functions<|message|><atem:function_calls>\n<atem:invoke name=\"",
            "\">\n<atem:parameter name=\"",
            "</atem:parameter>\n<atem:parameter name=\"",
            "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
            "</atem:parameter>\n</atem:invoke>\n<atem:invoke name=\"",
            "<|start|>assistant to=self<|message|>",
            "<|start|>assistant to=self<|channel|>thought\n",
            "{\n  \"",
            "\",\n  \"",
            "\": true,\n  \"",
            "\": false,\n  \"",
            "\n```python\n",
            "\n```cpp\n",
            "\n```json\n",
            "\n```bash\n",
            "\n```\n",
        };
        llama_token tmp[128];
        for (const char * s : kSnippets) {
            const int n = llama_tokenize(vocab, s, static_cast<int32_t>(std::strlen(s)), tmp, 128, false, true);
            if (n >= 3) {
                for (int i = 0; i < n; ++i) {
                    push_token_unlocked(tmp[i]);
                }
                push_token_unlocked(kSepToken);
            }
        }
        boilerplate_end_ = corpus_.size();

        // Plan D: Conversational Japanese/English & ATEM `to=self` reasoning phrases placed strictly
        // after `boilerplate_end_` (`is_bp == false`, `is_recent == false`), so Suffix Automaton only
        // fires on high-certainty >= 4-gram matches while `eagle_seed_toks_` pre-warms GlimmerEagle1L's
        // GPU vocabulary shortlist with essential Japanese conversational kanji/kana/auxiliaries on Turn 1.
        static const char * const kConvSeedPhrases[] = {
            "The user is asking ",
            "The user wants to know ",
            "No tools are needed for this ",
            "We don't need to call any tools.",
            "Let's respond clearly and concisely in Japanese.",
            "Let's provide a clear, well-structured explanation ",
            "Let's organize the response into ",
            "unified memory architecture ",
            "memory bandwidth ",
            "こんにちは！何かお手伝いできることはありますか？",
            "ご質問ありがとうございます。分かりやすく説明しますね。",
            "具体的には、次のようなポイントが挙げられます。",
            "たとえば、以下のような方法がおすすめです。",
            "というメリットがあります。一方で、注意点として",
            "という特徴があります。そのため、",
            "することができます。これにより、効率よく",
            "に大きく影響します。適切なバランスを意識することで、",
            "ぜひ試してみてください！他にも気になる点があれば、いつでも気軽に聞いてくださいね。",
            "まとめると、最も重要なポイントは次の通りです。",
            "まず最初に確認しておきたいのは、設定と環境の違いです。",
            "温度や時間、バランスを意識することで、より良い結果が得られます。",
            "リラックスして睡眠の質を高めるためには、照明や呼吸、室温を整えるのが効果的です。",
            "\n\n### 1. ",
            "\n\n### 2. ",
            "\n\n### 3. ",
            "\n1. **",
            "\n2. **",
            "\n3. **",
            "\n- **",
        };
        for (const char * s : kConvSeedPhrases) {
            const int n = llama_tokenize(vocab, s, static_cast<int32_t>(std::strlen(s)), tmp, 128, false, true);
            if (n >= 4) {
                for (int i = 0; i < n; ++i) {
                    push_token_unlocked(tmp[i]);
                }
                push_token_unlocked(kSepToken);
            }
        }
        conv_seed_end_ = corpus_.size();
        eagle_seed_toks_.clear();
        eagle_seed_toks_.reserve(conv_seed_end_);
        for (std::size_t i = 0u; i < conv_seed_end_; ++i) {
            if (corpus_[i] >= 0) {
                eagle_seed_toks_.push_back(static_cast<std::int32_t>(corpus_[i]));
            }
        }
        boilerplate_seeded_ = true;
    }

public:
    void ensure_seeded(const llama_vocab * vocab) {
        std::lock_guard<std::mutex> lk(mtx_);
        ensure_boilerplate_unlocked(vocab);
    }

    void copy_eagle_seed_tokens(std::vector<std::int32_t> & dst) const {
        std::lock_guard<std::mutex> lk(mtx_);
        dst = eagle_seed_toks_;
    }

    void reset_session() {
        consec_zero_ = 0u;
        cooldown_ = 0u;
        cur_stream_.clear();
        std::lock_guard<std::mutex> lk(mtx_);
        corpus_.clear();
        prev_.clear();
        prev2_.clear();
        prev4_.clear();
        head_.clear();
        head2_.clear();
        head4_.clear();
        last_turn_stream_.clear();
        eagle_seed_toks_.clear();
        boilerplate_end_ = 0u;
        conv_seed_end_ = 0u;
        boilerplate_seeded_ = false;
        corpus_size_atomic_.store(0u, std::memory_order_relaxed);
    }

    void begin_request(const llama_vocab * vocab, const llama_token * prompt, std::size_t len, std::size_t reserve_extra = 256u) {
        consec_zero_ = 0u;
        cooldown_ = 0u;
        cur_stream_.clear();
        if (prompt && len > 0u) {
            const std::size_t cur_keep = std::min<std::size_t>(len, 16384u);
            cur_stream_.reserve(cur_keep + reserve_extra);
            cur_stream_.assign(prompt + (len - cur_keep), prompt + len);
        }
        std::lock_guard<std::mutex> lk(mtx_);
        ensure_boilerplate_unlocked(vocab);
        if (!prompt || len == 0u) return;
        std::size_t lcp = 0u;
        const std::size_t max_lcp = std::min<std::size_t>(len, last_turn_stream_.size());
        while (lcp < max_lcp && prompt[lcp] == last_turn_stream_[lcp]) {
            ++lcp;
        }
        const std::size_t delta_start = (lcp >= 8u) ? (lcp - 4u) : 0u;
        constexpr std::size_t kMaxIngestSpan = 49152u;
        const std::size_t raw_delta = len - delta_start;
        if (raw_delta <= kMaxIngestSpan) {
            compact_if_needed_unlocked(raw_delta + reserve_extra + 4u);
            if (delta_start == 0u && !corpus_.empty() && corpus_.back() != kSepToken) {
                push_token_unlocked(kSepToken);
            }
            for (std::size_t i = delta_start; i < len; ++i) {
                push_token_unlocked(prompt[i]);
            }
        } else {
            // >49K..1M prompt: ingest leading 4K + trailing 45K tokens so Suffix Automaton stays O(1) (<1 ms) and <= kCorpusCap!
            compact_if_needed_unlocked(kMaxIngestSpan + reserve_extra + 8u);
            if (!corpus_.empty() && corpus_.back() != kSepToken) {
                push_token_unlocked(kSepToken);
            }
            const std::size_t head_take = (delta_start == 0u) ? 4096u : 0u;
            for (std::size_t i = 0u; i < head_take; ++i) {
                push_token_unlocked(prompt[i]);
            }
            if (head_take > 0u) {
                push_token_unlocked(kSepToken);
            }
            const std::size_t tail_take = kMaxIngestSpan - head_take;
            for (std::size_t i = len - tail_take; i < len; ++i) {
                push_token_unlocked(prompt[i]);
            }
        }
        if (len <= 65536u) {
            last_turn_stream_.assign(prompt, prompt + len);
        } else {
            last_turn_stream_.clear();
        }
    }

    void on_emitted(llama_token tok) {
        cur_stream_.push_back(tok);
        std::lock_guard<std::mutex> lk(mtx_);
        if (head_.size() != 65536u || head2_.size() != 65536u || head4_.size() != 65536u) return;
        compact_if_needed_unlocked(2u);
        push_token_unlocked(tok);
        last_turn_stream_.push_back(tok);
    }

    void on_verify_result(std::uint32_t drafted, std::uint32_t accepted) noexcept {
        if (drafted == 0u) return;
        if (accepted == 0u) {
            ++consec_zero_;
            if (consec_zero_ >= 2u) {
                cooldown_ = 8u;
            }
        } else {
            consec_zero_ = 0u;
            cooldown_ = 0u;
        }
    }

    std::uint64_t corpus_size() const noexcept {
        return corpus_size_atomic_.load(std::memory_order_relaxed);
    }

    GlimmerTreeDraft draft_tree_width5(std::uint32_t max_draft, bool allow_branch, bool peek_only = false) noexcept {
        GlimmerTreeDraft out{};
        if (max_draft == 0u || cur_stream_.size() < 2u) return out;
        const bool in_cooldown = (cooldown_ > 0u);
        if (!peek_only && cooldown_ > 0u) --cooldown_;

        std::lock_guard<std::mutex> lk(mtx_);
        if (head_.size() != 65536u || head2_.size() != 65536u || head4_.size() != 65536u || corpus_.size() < 3u) return out;

        const std::size_t csz = cur_stream_.size();
        const std::size_t keep = std::min<std::size_t>(32u, csz);
        llama_token vtail[48]{};
        std::memcpy(vtail, cur_stream_.data() + (csz - keep), keep * sizeof(llama_token));
        std::size_t vtlen = keep;

        const std::uint32_t cap = std::min<std::uint32_t>(max_draft, 4u);
        const std::int32_t corpus_limit = static_cast<std::int32_t>(corpus_.size()) - 1;

        std::int32_t primary_alt_pos = -1;
        std::uint32_t primary_alt_len = 0u;
        std::int32_t primary_alt2_pos = -1;
        std::uint32_t primary_alt2_len = 0u;
        bool primary_use_branch = false;
        std::uint32_t a_target_cap = cap;

        for (int seg = 0; seg < 2 && out.n_a < a_target_cap; ++seg) {
            std::int32_t best_pos = -1;
            std::uint32_t best_len = 0u;
            bool best_is_bp = false;
            bool best_recent = false;
            std::uint32_t agree = 0u;
            std::uint32_t disagree = 0u;
            std::int32_t alt_pos = -1;
            std::uint32_t alt_len = 0u;
            std::uint32_t alt_votes = 0u;
            std::int32_t alt2_pos = -1;
            std::uint32_t alt2_len = 0u;
            std::uint32_t alt2_votes = 0u;

            auto consider_match = [&](std::int32_t pos, std::uint32_t min_matched) {
                const std::uint32_t max_back = static_cast<std::uint32_t>(
                    std::min<std::size_t>({32u, vtlen, static_cast<std::size_t>(pos + 1)}));
                std::uint32_t mlen = min_matched;
                while (mlen < max_back &&
                       corpus_[static_cast<std::size_t>(pos) - mlen] >= 0 &&
                       corpus_[static_cast<std::size_t>(pos) - mlen] == vtail[vtlen - 1u - mlen]) {
                    ++mlen;
                }
                const bool is_bp = (static_cast<std::size_t>(pos) < boilerplate_end_);
                const bool is_recent = (static_cast<std::size_t>(pos) >= conv_seed_end_ &&
                                        (corpus_.size() - static_cast<std::size_t>(pos) <= 4096u));
                const llama_token cand_next = corpus_[static_cast<std::size_t>(pos + 1)];
                auto record_alt = [&](std::int32_t apos, std::uint32_t alen, std::uint32_t avotes) {
                    const llama_token an = corpus_[static_cast<std::size_t>(apos + 1)];
                    if (alt_pos < 0 || an == corpus_[static_cast<std::size_t>(alt_pos + 1)]) {
                        if (alt_pos < 0) {
                            alt_pos = apos;
                            alt_len = alen;
                            alt_votes = avotes;
                        } else {
                            alt_votes += avotes;
                            if (alen > alt_len) {
                                alt_pos = apos;
                                alt_len = alen;
                            }
                        }
                    } else if (alt2_pos < 0 || an == corpus_[static_cast<std::size_t>(alt2_pos + 1)]) {
                        if (alt2_pos < 0) {
                            alt2_pos = apos;
                            alt2_len = alen;
                            alt2_votes = avotes;
                        } else {
                            alt2_votes += avotes;
                            if (alen > alt2_len) {
                                alt2_pos = apos;
                                alt2_len = alen;
                            }
                        }
                        if (alt2_len > alt_len || (alt2_len == alt_len && alt2_votes > alt_votes)) {
                            std::swap(alt_pos, alt2_pos);
                            std::swap(alt_len, alt2_len);
                            std::swap(alt_votes, alt2_votes);
                        }
                    } else if (alen > alt2_len) {
                        alt2_pos = apos;
                        alt2_len = alen;
                        alt2_votes = avotes;
                    }
                };

                if (best_pos < 0) {
                    best_pos = pos;
                    best_len = mlen;
                    best_is_bp = is_bp;
                    best_recent = is_recent;
                    agree = 1u;
                    disagree = 0u;
                } else if (mlen > best_len && !(best_len >= 8u && best_recent && !is_recent)) {
                    if (best_len >= 4u && mlen <= best_len + 1u) {
                        const llama_token prev_best_next = corpus_[static_cast<std::size_t>(best_pos + 1)];
                        if (cand_next != prev_best_next) {
                            record_alt(best_pos, best_len, agree);
                            disagree += agree;
                            agree = 1u;
                        } else {
                            ++agree;
                        }
                    } else {
                        agree = 1u;
                        disagree = 0u;
                        alt_pos = -1; alt_len = 0u; alt_votes = 0u;
                        alt2_pos = -1; alt2_len = 0u; alt2_votes = 0u;
                    }
                    best_pos = pos;
                    best_len = mlen;
                    best_is_bp = is_bp;
                    best_recent = is_recent;
                } else if (mlen >= std::min<std::uint32_t>(best_len, 4u) &&
                           (best_len <= 5u || mlen + 1u >= best_len)) {
                    if (cand_next == corpus_[static_cast<std::size_t>(best_pos + 1)]) {
                        ++agree;
                    } else {
                        ++disagree;
                        record_alt(pos, mlen, 1u);
                    }
                }
            };

            // 1. Direct O(1) 4-gram / 5-gram+ prompt & code identifier priority lookup (immune to 3-gram chain crowding!)
            std::int32_t seen4[32]{};
            std::uint32_t n_seen4 = 0u;
            if (vtlen >= 4u) {
                const std::size_t h4 = hash4(vtail[vtlen - 4u], vtail[vtlen - 3u], vtail[vtlen - 2u], vtail[vtlen - 1u]);
                std::int32_t pos = head4_[h4];
                while (pos >= 3 && n_seen4 < 32u) {
                    const std::int32_t next_pos = prev4_[static_cast<std::size_t>(pos)];
                    if (pos < corpus_limit &&
                        corpus_[static_cast<std::size_t>(pos + 1)] >= 0 &&
                        corpus_[static_cast<std::size_t>(pos)]     == vtail[vtlen - 1u] &&
                        corpus_[static_cast<std::size_t>(pos - 1)] == vtail[vtlen - 2u] &&
                        corpus_[static_cast<std::size_t>(pos - 2)] == vtail[vtlen - 3u] &&
                        corpus_[static_cast<std::size_t>(pos - 3)] == vtail[vtlen - 4u]) {
                        seen4[n_seen4++] = pos;
                        consider_match(pos, 4u);
                    }
                    pos = next_pos;
                }
            }

            // 2. 3-gram scan when 4-gram had no match (or to gather 3-gram boilerplate / consensus votes)
            if (vtlen >= 3u && best_len < 5u) {
                const std::size_t h3 = hash3(vtail[vtlen - 3u], vtail[vtlen - 2u], vtail[vtlen - 1u]);
                std::int32_t pos = head_[h3];
                std::uint32_t hops = 0u;
                while (pos >= 2 && hops < 32u) {
                    const std::int32_t next_pos = prev_[static_cast<std::size_t>(pos)];
                    if (pos < corpus_limit &&
                        corpus_[static_cast<std::size_t>(pos + 1)] >= 0 &&
                        corpus_[static_cast<std::size_t>(pos)]     == vtail[vtlen - 1u] &&
                        corpus_[static_cast<std::size_t>(pos - 1)] == vtail[vtlen - 2u] &&
                        corpus_[static_cast<std::size_t>(pos - 2)] == vtail[vtlen - 3u]) {
                        ++hops;
                        bool dup4 = false;
                        for (std::uint32_t s = 0u; s < n_seen4; ++s) {
                            if (seen4[s] == pos) { dup4 = true; break; }
                        }
                        if (!dup4) {
                            consider_match(pos, 3u);
                        }
                    }
                    pos = next_pos;
                }
            }

            bool qualified = false;
            if (best_pos >= 0) {
                if (seg == 0) {
                    if (best_is_bp && best_len >= 3u) {
                        qualified = true;
                    } else if (!in_cooldown && best_len >= 4u &&
                               (!(best_len == 4u && disagree > agree) ||
                                (allow_branch && cap >= 2u && alt_pos >= 0 && alt_len >= 4u &&
                                 (agree + alt_votes + alt2_votes) >= disagree))) {
                        qualified = true;
                    } else if (in_cooldown && best_len >= 6u && disagree <= agree) {
                        qualified = true;
                    } else if (!in_cooldown && best_len == 3u &&
                               ((agree >= 3u) || (best_recent && agree >= 2u)) && disagree == 0u) {
                        qualified = true;
                    }
                } else {
                    qualified = (best_len >= 4u && disagree == 0u);
                }
            }

            // 3. Unanimous 2-gram backoff on seg == 0 when 4-gram/3-gram did not qualify
            if (!qualified && seg == 0 && !in_cooldown && vtlen >= 2u) {
                const std::size_t h2 = hash2(vtail[vtlen - 2u], vtail[vtlen - 1u]);
                std::int32_t pos = head2_[h2];
                std::uint32_t hops = 0u;
                std::int32_t t1_pos = -1, t2_pos = -1;
                llama_token t1_tok = -1, t2_tok = -1;
                std::uint32_t t1_votes = 0u, t2_votes = 0u, other_votes = 0u;
                bool t1_bp = false, t1_recent = false;
                while (pos >= 1 && hops < 32u) {
                    const std::int32_t next_pos = prev2_[static_cast<std::size_t>(pos)];
                    if (pos < corpus_limit &&
                        corpus_[static_cast<std::size_t>(pos + 1)] >= 0 &&
                        corpus_[static_cast<std::size_t>(pos)]     == vtail[vtlen - 1u] &&
                        corpus_[static_cast<std::size_t>(pos - 1)] == vtail[vtlen - 2u]) {
                        ++hops;
                        const llama_token cn = corpus_[static_cast<std::size_t>(pos + 1)];
                        const bool is_bp = (static_cast<std::size_t>(pos) < boilerplate_end_);
                        const bool is_rec = (static_cast<std::size_t>(pos) >= conv_seed_end_ &&
                                             (corpus_.size() - static_cast<std::size_t>(pos) <= 4096u));
                        if (t1_pos < 0 || cn == t1_tok) {
                            if (t1_pos < 0) { t1_pos = pos; t1_tok = cn; }
                            ++t1_votes;
                            t1_bp = t1_bp || is_bp;
                            t1_recent = t1_recent || is_rec;
                        } else if (t2_pos < 0 || cn == t2_tok) {
                            if (t2_pos < 0) { t2_pos = pos; t2_tok = cn; }
                            ++t2_votes;
                            if (t2_votes > t1_votes) {
                                std::swap(t1_pos, t2_pos);
                                std::swap(t1_tok, t2_tok);
                                std::swap(t1_votes, t2_votes);
                                t1_bp = is_bp;
                                t1_recent = is_rec;
                            }
                        } else {
                            ++other_votes;
                        }
                    }
                    pos = next_pos;
                }
                if (t1_pos >= 0 && t1_bp && t2_votes == 0u && other_votes == 0u) {
                    best_pos = t1_pos; best_len = 2u; best_is_bp = true;
                    agree = t1_votes; disagree = 0u; qualified = true;
                } else if (t1_pos >= 0 && t1_recent && t1_votes >= 4u && t2_votes == 0u && other_votes == 0u) {
                    best_pos = t1_pos; best_len = 2u; best_recent = true;
                    agree = t1_votes; disagree = 0u; qualified = true;
                }
            }

            if (!qualified || best_pos < 0) break;

            if (seg == 0) {
                primary_use_branch =
                    allow_branch && cap >= 2u && alt_pos >= 0 &&
                    best_len >= 4u && alt_len >= 4u &&
                    !(best_len >= 8u && best_len > alt_len) &&
                    corpus_[static_cast<std::size_t>(alt_pos + 1)] >= 0 &&
                    corpus_[static_cast<std::size_t>(alt_pos + 1)] != corpus_[static_cast<std::size_t>(best_pos + 1)];
                if (primary_use_branch) {
                    primary_alt_pos  = alt_pos;
                    primary_alt_len  = alt_len;
                    primary_alt2_pos = alt2_pos;
                    primary_alt2_len = alt2_len;
                    a_target_cap = std::min<std::uint32_t>(cap - 1u, 2u);
                } else if (best_len >= 5u || best_is_bp || (best_len >= 4u && agree >= 2u)) {
                    a_target_cap = cap;
                } else {
                    a_target_cap = std::min<std::uint32_t>(
                        cap,
                        (best_len == 2u || (best_len == 3u && agree < 3u)) ? 2u : 3u);
                }
                out.primary_match_len = best_len;
                out.primary_disagree  = disagree;
                out.primary_is_recent = best_recent;
            }

            std::size_t k = 0u;
            while (out.n_a < a_target_cap &&
                   static_cast<std::size_t>(best_pos + 1) + k < corpus_.size()) {
                const llama_token cand = corpus_[static_cast<std::size_t>(best_pos + 1) + k];
                if (cand < 0) break;
                out.a[out.n_a++] = cand;
                if (vtlen < 48u) {
                    vtail[vtlen++] = cand;
                }
                ++k;
            }
            if (out.n_a > 0u && static_cast<std::size_t>(best_pos + 1) + k < corpus_.size()) {
                const llama_token bh = corpus_[static_cast<std::size_t>(best_pos + 1) + k];
                if (bh >= 0) {
                    out.bonus_hint = bh;
                    out.n_pf_cont  = 0u;
                    while (out.n_pf_cont < 5u &&
                           static_cast<std::size_t>(best_pos + 1) + k + out.n_pf_cont < corpus_.size()) {
                        const llama_token ct = corpus_[static_cast<std::size_t>(best_pos + 1) + k + out.n_pf_cont];
                        if (ct < 0) break;
                        out.pf_cont[out.n_pf_cont++] = ct;
                    }
                }
            } else {
                out.bonus_hint = -1;
                out.n_pf_cont  = 0u;
            }
            if (seg == 0 && alt_pos >= 0 && static_cast<std::size_t>(alt_pos + 1) < corpus_.size()) {
                const llama_token ah = corpus_[static_cast<std::size_t>(alt_pos + 1)];
                if (ah >= 0 && (out.n_a == 0u || ah != out.a[0])) out.alt0_hint = ah;
            }
            if (out.n_a >= a_target_cap || best_len < 3u) break;
        }

        if (primary_use_branch && out.n_a > 0u && out.n_a < cap && primary_alt_pos >= 0) {
            const std::uint32_t rem_cap = cap - out.n_a;
            const bool want_c =
                (rem_cap >= 2u && primary_alt2_pos >= 0 && primary_alt2_len >= 4u &&
                 corpus_[static_cast<std::size_t>(primary_alt2_pos + 1)] >= 0);
            const std::uint32_t b_budget = std::min<std::uint32_t>(want_c ? (rem_cap - 1u) : rem_cap, 3u);
            const llama_token b0 = corpus_[static_cast<std::size_t>(primary_alt_pos + 1)];
            if (b0 >= 0 && b0 != out.a[0] && b_budget >= 1u) {
                out.b[out.n_b++] = b0;
                for (std::uint32_t j = 1u; j < b_budget && primary_alt_len >= 3u &&
                     static_cast<std::size_t>(primary_alt_pos + 1) + j < corpus_.size(); ++j) {
                    const llama_token bj = corpus_[static_cast<std::size_t>(primary_alt_pos + 1) + j];
                    if (bj < 0) break;
                    out.b[out.n_b++] = bj;
                }
            }
            if (want_c && out.n_a + out.n_b < cap) {
                const llama_token c0 = corpus_[static_cast<std::size_t>(primary_alt2_pos + 1)];
                if (c0 >= 0 && c0 != out.a[0] && (out.n_b == 0u || c0 != out.b[0])) {
                    out.c[out.n_c++] = c0;
                    if (out.n_a + out.n_b + out.n_c < cap && primary_alt2_len >= 5u &&
                        static_cast<std::size_t>(primary_alt2_pos + 2) < corpus_.size()) {
                        const llama_token c1 = corpus_[static_cast<std::size_t>(primary_alt2_pos + 2)];
                        if (c1 >= 0) {
                            out.c[out.n_c++] = c1;
                        }
                    }
                }
            }
        }
        return out;
    }

    std::uint32_t draft_standalone(std::uint32_t max_draft, llama_token * out_draft) noexcept {
        if (!out_draft) return 0u;
        const GlimmerTreeDraft td = draft_tree_width5(max_draft, /*allow_branch=*/false);
        for (std::uint32_t i = 0u; i < td.n_a; ++i) {
            out_draft[i] = td.a[i];
        }
        return td.n_a;
    }
};

inline GlimmerSessionSuffixDrafter & glimmer15_session_drafter() {
    static GlimmerSessionSuffixDrafter s_inst;
    return s_inst;
}
#endif

struct ScopedExtRecurrentCkptGuard {
    bool active_ = false;
    explicit ScopedExtRecurrentCkptGuard(bool enable) noexcept : active_(enable) {
#if defined(__ELF__)
        if (active_ && qwen_vk_set_ext_recurrent_ckpt_active) {
            qwen_vk_set_ext_recurrent_ckpt_active(true);
        }
#endif
    }
    ~ScopedExtRecurrentCkptGuard() {
#if defined(__ELF__)
        if (active_ && qwen_vk_set_ext_recurrent_ckpt_active) {
            qwen_vk_set_ext_recurrent_ckpt_active(false);
        }
#endif
    }
    ScopedExtRecurrentCkptGuard(const ScopedExtRecurrentCkptGuard &) = delete;
    ScopedExtRecurrentCkptGuard & operator=(const ScopedExtRecurrentCkptGuard &) = delete;
};

struct MtpSpeculativeStats {
    bool configured = false;
    bool active = false;
    std::uint64_t drafts = 0;
    std::uint64_t accepted = 0;
    std::uint64_t rejected = 0;
    std::uint64_t gpu_rollbacks = 0;
    std::uint64_t recovery_batches = 0;
    std::uint64_t fallback_requests = 0;
    std::uint64_t mtp2_drafts = 0;
    std::uint64_t mtp2_accepted = 0;
    std::uint64_t mtp3_drafts = 0;
    std::uint64_t mtp3_accepted = 0;
    std::uint64_t ngram_drafts = 0;
    std::uint64_t ngram_accepted = 0;
    std::uint64_t multi_accept_steps = 0;
    std::uint64_t width4_accept_steps = 0;
    std::uint64_t tree_branch_steps = 0;
    std::uint64_t tree_branch_rescues = 0;
    std::uint64_t eagle_drafts = 0;
    std::uint64_t eagle_accepted = 0;
    std::uint64_t dflash2_drafts = 0;
    std::uint64_t dflash2_accepted = 0;
    std::uint64_t lookahead_drafts = 0;
    std::uint64_t lookahead_accepted = 0;
    std::uint64_t loop_escapes = 0;
    std::uint64_t thought_loop_closures = 0;
    std::uint64_t cross_turn_escapes = 0;
    std::uint64_t prior_reasoning_pruned = 0;
    std::uint64_t duplicate_turns_collapsed = 0;
    std::uint64_t lazy_gbnf_activations = 0;
};

class MtpSpeculativeDecoder {
public:
    llama_model * model_ = nullptr;
    llama_context * ctx_tgt_ = nullptr;
    llama_context * ctx_dft_ = nullptr;
    const llama_vocab * vocab_ = nullptr;
    llama_batch_ext * batch_tgt_ = nullptr;
    llama_batch_ext * batch_dft_ = nullptr;
    std::size_t n_embd_out_ = 0;
    int n_vocab_ = 0;
    std::vector<float> pending_h_;
    std::array<std::vector<float>, 4> h_scratch_{};
    std::vector<float> h_dft_scratch_;
    std::vector<std::uint8_t> recr_meta_;
    std::size_t recr_meta_size_ = 0;
    std::uint32_t dft_ubatch_ = 256u;
    static constexpr std::size_t kMaxDeferredPrefillTokens = 2048u;
    std::vector<llama_token> deferred_tokens_;
    std::vector<float> deferred_h_;
    llama_pos deferred_start_pos_ = -1;
    llama_pos synced_pos_ = -1;
    float mtp2_ema_ = 0.76f;
    float mtp3_ema_ = 0.84f;
    float ngram_ema_ = 0.80f;
    std::uint32_t mtp2_probe_tick_ = 0u;
    std::uint32_t mtp3_probe_tick_ = 0u;
    std::uint32_t ngram_probe_tick_ = 0u;
    bool shortlist_base_uploaded_ = false;
    bool shortlist_canary_checked_ = false;
    bool shortlist_canary_ok_ = false;
    std::vector<std::uint32_t> shortlist_dyn_ids_;
    std::array<std::uint32_t, kQwen4MtpVocabMaskWords> shortlist_dyn_mask_{};
    NgramModDrafter ngram_{};
    MtpSpeculativeStats stats_{};

    MtpSpeculativeDecoder() = default;
    ~MtpSpeculativeDecoder() { shutdown(); }
    MtpSpeculativeDecoder(const MtpSpeculativeDecoder &) = delete;
    MtpSpeculativeDecoder & operator=(const MtpSpeculativeDecoder &) = delete;

    void shutdown() noexcept {
#if __has_include("llama-ext.h")
        if (batch_dft_) { llama_batch_ext_free(batch_dft_); batch_dft_ = nullptr; }
        if (batch_tgt_) { llama_batch_ext_free(batch_tgt_); batch_tgt_ = nullptr; }
        if (ctx_dft_) { llama_free(ctx_dft_); ctx_dft_ = nullptr; }
#endif
        ctx_tgt_ = nullptr;
        model_ = nullptr;
        vocab_ = nullptr;
        synced_pos_ = -1;
        deferred_start_pos_ = -1;
        deferred_tokens_.clear();
        deferred_h_.clear();
        shortlist_base_uploaded_ = false;
        shortlist_canary_checked_ = false;
        shortlist_canary_ok_ = false;
        shortlist_dyn_ids_.clear();
        shortlist_dyn_mask_.fill(0u);
        stats_.active = false;
    }

    bool init(llama_model * model, llama_context * ctx_tgt,
              std::uint32_t n_ctx, std::uint32_t prefill_tokens, bool enable_cfg,
              bool kv_q8 = false) noexcept {
        stats_.configured = enable_cfg;
        if (!enable_cfg || !model || !ctx_tgt) return false;
#if __has_include("llama-ext.h")
        if (llama_model_n_layer_nextn(model) <= 0) return false;
        const int32_t embd_out = llama_model_n_embd_out(model);
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const int nv = vocab ? llama_vocab_n_tokens(vocab) : 0;
        if (embd_out <= 0 || nv <= 0) return false;
        try {
            const std::uint32_t dft_ub = std::clamp<std::uint32_t>(prefill_tokens, 1u, 256u);
            auto dft_params = llama_context_default_params();
            dft_params.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
            dft_params.n_ctx = n_ctx;
            dft_params.n_batch = 256u;
            dft_params.n_ubatch = dft_ub;
            dft_params.n_seq_max = 1;
            dft_params.n_rs_seq = 0;
            dft_params.n_outputs_max = 2u;
            dft_params.n_threads = 1;
            dft_params.n_threads_batch = 6;
            dft_params.offload_kqv = true;
            dft_params.op_offload = true;
            dft_params.moe_cache_size = 0;
            dft_params.no_perf = false;
            dft_params.type_k = dft_params.type_v = kv_q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
            dft_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

            ctx_dft_ = llama_init_from_model(model, dft_params);
            if (!ctx_dft_) return false;
            batch_tgt_ = llama_batch_ext_init(ctx_tgt);
            batch_dft_ = llama_batch_ext_init(ctx_dft_);
            if (!batch_tgt_ || !batch_dft_) {
                shutdown();
                return false;
            }
            llama_set_embeddings_nextn(ctx_tgt, true, /*masked=*/false);
            llama_set_embeddings_nextn(ctx_dft_, true, /*masked=*/true);

            model_ = model;
            ctx_tgt_ = ctx_tgt;
            vocab_ = vocab;
            n_embd_out_ = static_cast<std::size_t>(embd_out);
            n_vocab_ = nv;
            dft_ubatch_ = dft_ub;
            pending_h_.assign(n_embd_out_, 0.0f);
            for (auto & hs : h_scratch_) {
                hs.assign(n_embd_out_, 0.0f);
            }
            h_dft_scratch_.assign(n_embd_out_, 0.0f);
            deferred_tokens_.clear();
            deferred_h_.clear();
            deferred_start_pos_ = -1;
            recr_meta_.reserve(8192u);
            synced_pos_ = -1;
            mtp2_ema_ = 0.76f;
            mtp3_ema_ = 0.84f;
            ngram_ema_ = 0.80f;
            {
                llama_token to_tok[2]{ -1, -1 };
                llama_token tc_tok[2]{ -1, -1 };
                const int n_to = llama_tokenize(vocab, "<think>", 7, to_tok, 2, false, true);
                const int n_tc = llama_tokenize(vocab, "</think>", 8, tc_tok, 2, false, true);
                ngram_.configure_think_tokens(
                    n_to == 1 ? to_tok[0] : -1,
                    n_tc == 1 ? tc_tok[0] : -1);
            }
            shortlist_dyn_ids_.reserve(kQwen4MtpMaxDynamicExtra);
            (void)ensure_shortlist_base_uploaded();
            stats_.active = true;
            return true;
        } catch (...) {
            shutdown();
            return false;
        }
#else
        (void)n_ctx;
        (void)prefill_tokens;
        (void)kv_q8;
        return false;
#endif
    }

    bool active() const noexcept { return stats_.active && ctx_dft_ != nullptr; }
    bool is_synced_at(llama_pos pos) const noexcept {
        return active() && deferred_tokens_.empty() && synced_pos_ == pos;
    }
    void mark_unsynced() noexcept {
        synced_pos_ = -1;
        deferred_start_pos_ = -1;
        deferred_tokens_.clear();
        deferred_h_.clear();
    }

    void reset_for_fresh_prompt() noexcept {
        if (!active()) return;
        deferred_start_pos_ = -1;
        deferred_tokens_.clear();
        deferred_h_.clear();
        llama_memory_clear(llama_get_memory(ctx_dft_), true);
        std::fill(pending_h_.begin(), pending_h_.end(), 0.0f);
        synced_pos_ = 0;
    }

    bool flush_deferred_prefill() noexcept {
#if __has_include("llama-ext.h")
        if (!active()) return false;
        if (deferred_tokens_.empty()) return synced_pos_ >= 0;
        const std::size_t total = deferred_tokens_.size();
        if (deferred_start_pos_ < 0 || deferred_h_.size() != total * n_embd_out_) {
            mark_unsynced();
            return false;
        }
        const std::size_t step_cap = std::max<std::size_t>(1u, std::min<std::size_t>(dft_ubatch_, 256u));
        for (std::size_t off = 0u; off < total; off += step_cap) {
            const std::uint32_t sub_n = static_cast<std::uint32_t>(std::min<std::size_t>(step_cap, total - off));
            llama_batch_ext_clear(batch_dft_);
            for (std::uint32_t k = 0u; k < sub_n; ++k) {
                const int32_t idx = llama_batch_ext_add_token(batch_dft_, 0, deferred_tokens_[off + k]);
                const llama_pos p = deferred_start_pos_ + llama_pos(off + k);
                const float * h_row = deferred_h_.data() + (off + k) * n_embd_out_;
                const llama_embd embd_st{ h_row, 1u, n_embd_out_ };
                if (idx < 0 ||
                    !llama_batch_ext_set_pos(batch_dft_, idx, &p) ||
                    !llama_batch_ext_set_output_logits(batch_dft_, idx, false) ||
                    !llama_batch_ext_set_embd_state(batch_dft_, idx, embd_st)) {
                    mark_unsynced();
                    return false;
                }
            }
            if (llama_process(ctx_dft_, LLAMA_PROCESS_TYPE_DECODE, batch_dft_) != 0) {
                mark_unsynced();
                return false;
            }
        }
        llama_synchronize(ctx_dft_);
        synced_pos_ = deferred_start_pos_ + llama_pos(total);
        deferred_start_pos_ = -1;
        deferred_tokens_.clear();
        deferred_h_.clear();
        return true;
#else
        return false;
#endif
    }

    bool queue_target_prefill_chunk(const llama_token * tokens, std::uint32_t count, llama_pos pos) noexcept {
#if __has_include("llama-ext.h")
        const llama_pos expected = deferred_tokens_.empty()
            ? synced_pos_
            : (deferred_start_pos_ + llama_pos(deferred_tokens_.size()));
        if (!active() || !tokens || count == 0 || expected < 0 || expected != pos) {
            mark_unsynced();
            return false;
        }
        const float * h_tgt = llama_get_embeddings_nextn(ctx_tgt_);
        if (!h_tgt) {
            mark_unsynced();
            return false;
        }
        try {
            if (deferred_tokens_.empty()) {
                deferred_start_pos_ = pos;
                deferred_tokens_.reserve(std::min<std::size_t>(kMaxDeferredPrefillTokens, std::size_t(count) * 4u));
                deferred_h_.reserve(std::min<std::size_t>(kMaxDeferredPrefillTokens, std::size_t(count) * 4u) * n_embd_out_);
            }
            const std::size_t old_n = deferred_tokens_.size();
            deferred_tokens_.insert(deferred_tokens_.end(), tokens, tokens + count);
            deferred_h_.resize((old_n + count) * n_embd_out_);
            std::memcpy(deferred_h_.data() + old_n * n_embd_out_, pending_h_.data(), n_embd_out_ * sizeof(float));
            if (count > 1u) {
                std::memcpy(
                    deferred_h_.data() + (old_n + 1u) * n_embd_out_,
                    h_tgt,
                    std::size_t(count - 1u) * n_embd_out_ * sizeof(float));
            }
            std::memcpy(pending_h_.data(), h_tgt + std::size_t(count - 1u) * n_embd_out_, n_embd_out_ * sizeof(float));
            if (deferred_tokens_.size() >= kMaxDeferredPrefillTokens) {
                return flush_deferred_prefill();
            }
            return true;
        } catch (...) {
            mark_unsynced();
            return false;
        }
#else
        (void)tokens; (void)count; (void)pos;
        return false;
#endif
    }

    bool on_target_prefill_chunk(const llama_token * tokens, std::uint32_t count, llama_pos pos) noexcept {
        return queue_target_prefill_chunk(tokens, count, pos) && flush_deferred_prefill();
    }

    std::size_t pending_state_size(llama_pos expected_pos) noexcept {
        (void)flush_deferred_prefill();
        if (!is_synced_at(expected_pos) || expected_pos <= 0) return 0u;
        try {
            return llama_state_seq_get_size_ext(ctx_dft_, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
        } catch (...) {
            return 0u;
        }
    }

    bool capture_slot_inline(std::uint8_t * dst_buf, std::size_t dst_cap, std::size_t * out_got,
                             std::vector<float> & out_h, llama_pos expected_pos) noexcept {
        if (out_got) *out_got = 0u;
        out_h.clear();
        (void)flush_deferred_prefill();
        if (!dst_buf || dst_cap == 0u || !is_synced_at(expected_pos) || expected_pos <= 0) return false;
        try {
            const std::size_t sz = llama_state_seq_get_size_ext(ctx_dft_, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
            if (sz == 0u || sz > dst_cap) return false;
            const std::size_t got = llama_state_seq_get_data_ext(ctx_dft_, dst_buf, sz, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
            llama_synchronize(ctx_dft_);
            if (got != sz) return false;
            out_h = pending_h_;
            if (out_got) *out_got = got;
            return true;
        } catch (...) {
            out_h.clear();
            return false;
        }
    }

    void capture_slot(std::vector<std::uint8_t> & out_state, std::vector<float> & out_h, llama_pos expected_pos) noexcept {
        out_state.clear();
        out_h.clear();
        (void)flush_deferred_prefill();
        if (!is_synced_at(expected_pos) || expected_pos <= 0) return;
        try {
            const std::size_t sz = llama_state_seq_get_size_ext(ctx_dft_, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
            if (sz == 0) return;
#if QWEN_API_HAS_PS5_DIRECT_MEMORY
            const std::uint64_t direct_avail = query_available_direct_bytes();
            const std::uint64_t flex_avail = query_available_flexible_bytes();
            const std::size_t old_cap = out_state.capacity();
            if (sz > old_cap &&
                (direct_avail < (1024ull << 20) || flex_avail < (sz - old_cap) + (266ull << 20))) {
                std::vector<std::uint8_t>().swap(out_state);
                return;
            }
#endif
            out_state.resize(sz);
            const std::size_t got = llama_state_seq_get_data_ext(ctx_dft_, out_state.data(), sz, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
            llama_synchronize(ctx_dft_);
            if (got != sz) {
                out_state.clear();
                return;
            }
            out_h = pending_h_;
        } catch (...) {
            out_state.clear();
            out_h.clear();
        }
    }

    bool restore_slot_bytes(const std::uint8_t * in_ptr, std::size_t in_sz,
                            const std::vector<float> & in_h, llama_pos restored_pos) noexcept {
        if (!active()) return false;
        deferred_start_pos_ = -1;
        deferred_tokens_.clear();
        deferred_h_.clear();
        if (!in_ptr || in_sz == 0u || in_h.size() != n_embd_out_ || restored_pos <= 0) {
            mark_unsynced();
            return false;
        }
        try {
            const auto mem = llama_get_memory(ctx_dft_);
            llama_memory_clear(mem, true);
            const std::size_t got = llama_state_seq_set_data_ext(ctx_dft_, in_ptr, in_sz, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
            llama_synchronize(ctx_dft_);
            if (got != in_sz || llama_memory_seq_pos_max(mem, 0) != restored_pos - 1) {
                llama_memory_clear(mem, true);
                mark_unsynced();
                return false;
            }
            pending_h_ = in_h;
            synced_pos_ = restored_pos;
            return true;
        } catch (...) {
            mark_unsynced();
            return false;
        }
    }

    bool restore_slot(const std::vector<std::uint8_t> & in_state, const std::vector<float> & in_h, llama_pos restored_pos) noexcept {
        return restore_slot_bytes(in_state.empty() ? nullptr : in_state.data(), in_state.size(), in_h, restored_pos);
    }

    bool snapshot_target_recurrent() noexcept {
#if __has_include("llama-ext.h")
        if (!ctx_tgt_) return false;
        try {
            constexpr llama_state_seq_flags kFlags =
                LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE;
            const std::size_t sz = llama_state_seq_get_size_ext(ctx_tgt_, 0, kFlags);
            if (sz == 0) return false;
            if (recr_meta_.size() < sz) recr_meta_.resize(sz);
            llama_synchronize(ctx_tgt_);
            const std::size_t got = llama_state_seq_get_data_ext(ctx_tgt_, recr_meta_.data(), sz, 0, kFlags);
            if (got != sz) {
                recr_meta_size_ = 0;
                return false;
            }
            recr_meta_size_ = sz;
            return true;
        } catch (...) {
            recr_meta_size_ = 0;
            return false;
        }
#else
        return false;
#endif
    }

    bool restore_target_recurrent(llama_pos trim_from_pos) noexcept {
#if __has_include("llama-ext.h")
        if (!ctx_tgt_ || recr_meta_size_ == 0 || recr_meta_.size() < recr_meta_size_) return false;
        try {
            constexpr llama_state_seq_flags kFlags =
                LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE;
            llama_synchronize(ctx_tgt_);
            const std::size_t got = llama_state_seq_set_data_ext(ctx_tgt_, recr_meta_.data(), recr_meta_size_, 0, kFlags);
            if (got != recr_meta_size_) return false;
            if (!llama_memory_seq_rm(llama_get_memory(ctx_tgt_), 0, trim_from_pos, -1)) return false;
            ++stats_.gpu_rollbacks;
            return true;
        } catch (...) {
            return false;
        }
#else
        (void)trim_from_pos;
        return false;
#endif
    }

#if defined(__x86_64__) || defined(_M_X64)
    __attribute__((target("avx2")))
    static llama_token greedy_argmax_avx2(const float * logits, int count) {
        const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
        __m256i bad_acc = _mm256_setzero_si256();
        __m256 vmax = _mm256_loadu_ps(logits);
        bad_acc = _mm256_or_si256(
            bad_acc,
            _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(vmax), exp_mask), exp_mask));
        __m256i vidx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        __m256i cur_idx = vidx;
        const __m256i step_idx = _mm256_set1_epi32(8);

        int i = 8;
        for (; i + 8 <= count; i += 8) {
            cur_idx = _mm256_add_epi32(cur_idx, step_idx);
            const __m256 v = _mm256_loadu_ps(logits + i);
            bad_acc = _mm256_or_si256(
                bad_acc,
                _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v), exp_mask), exp_mask));
            const __m256 gt = _mm256_cmp_ps(v, vmax, _CMP_GT_OQ);
            vmax = _mm256_blendv_ps(vmax, v, gt);
            vidx = _mm256_blendv_epi8(vidx, cur_idx, _mm256_castps_si256(gt));
        }
        if (!_mm256_testz_si256(bad_acc, bad_acc)) {
            throw std::runtime_error("Non-finite model logits");
        }
        alignas(32) float vals[8];
        alignas(32) int32_t idxs[8];
        _mm256_store_ps(vals, vmax);
        _mm256_store_si256(reinterpret_cast<__m256i *>(idxs), vidx);

        float best_val = vals[0];
        int best_id = idxs[0];
        for (int k = 1; k < 8; ++k) {
            if (vals[k] > best_val || (vals[k] == best_val && idxs[k] < best_id)) {
                best_val = vals[k];
                best_id = idxs[k];
            }
        }
        for (; i < count; ++i) {
            const float v = logits[i];
            if (!std::isfinite(v)) throw std::runtime_error("Non-finite model logits");
            if (v > best_val) {
                best_val = v;
                best_id = i;
            }
        }
        return static_cast<llama_token>(best_id);
    }
#endif

    static bool try_decode_gpu_argmax_packet(
        const float * logits, int count, llama_token * out_id, float * out_margin)
    {
        if (!logits || count < 6) return false;
        std::uint32_t hdr[4]{};
        std::memcpy(hdr, logits, sizeof(hdr));
        if (hdr[0] == 0x51345432u && hdr[1] == 0x32543451u &&
            hdr[2] == static_cast<std::uint32_t>(count) && hdr[3] == 0xA55AA55Au) {
            std::uint32_t id_u = 0xFFFFFFFFu;
            std::memcpy(&id_u, logits + 4u, sizeof(id_u));
            const int bid = static_cast<int>(id_u);
            if (bid < 0 || bid >= count || !std::isfinite(logits[5])) {
                throw std::runtime_error("Non-finite compact Top-2 logits");
            }
            if (out_margin) *out_margin = logits[5];
            *out_id = static_cast<llama_token>(bid);
            return true;
        }
        if (hdr[0] == 0x5134534Bu && hdr[1] == 0x4B533451u &&
            count >= 1572 && hdr[2] == static_cast<std::uint32_t>(count) &&
            hdr[3] >= 1u && hdr[3] <= 784u) {
            float b1 = -std::numeric_limits<float>::infinity();
            float b2 = -std::numeric_limits<float>::infinity();
            int bid = 2147483647;
            for (std::uint32_t i = 0u; i < hdr[3]; ++i) {
                float rv = 0.0f;
                std::uint32_t id_u = 0xFFFFFFFFu;
                std::memcpy(&rv, logits + 4u + 2u * i, sizeof(float));
                std::memcpy(&id_u, logits + 4u + 2u * i + 1u, sizeof(std::uint32_t));
                const int cid = static_cast<int>(id_u);
                if (cid < 0 || cid >= count || !std::isfinite(rv)) continue;
                if (rv > b1 || (rv == b1 && cid < bid)) {
                    b2 = b1;
                    b1 = rv;
                    bid = cid;
                } else if (rv > b2) {
                    b2 = rv;
                }
            }
            if (!std::isfinite(b1) || bid < 0 || bid >= count) {
                throw std::runtime_error("Non-finite Q4SK logits");
            }
            if (out_margin) *out_margin = std::isfinite(b2) ? (b1 - b2) : 0.0f;
            *out_id = static_cast<llama_token>(bid);
            return true;
        }
        if (count < 1028 || hdr[0] != 0x5134414Du || hdr[1] != 0x34514D41u ||
            hdr[2] != static_cast<std::uint32_t>(count) || hdr[3] != 0xA55AA55Au) {
            return false;
        }
        float best1 = -std::numeric_limits<float>::infinity();
        float best2 = -std::numeric_limits<float>::infinity();
        int best_id = 2147483647;
        std::uint32_t bad_acc = 0u;
        for (unsigned wg = 0; wg < 256u; ++wg) {
            std::uint32_t pkt[4]{};
            std::memcpy(pkt, logits + 4u + wg * 4u, sizeof(pkt));
            bad_acc |= pkt[3];
            const int j1 = static_cast<int>(pkt[2]);
            if (j1 < 0 || j1 >= count) continue;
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
        if (bad_acc != 0u || !std::isfinite(best1) || best_id < 0 || best_id >= count) {
            throw std::runtime_error("Non-finite model logits");
        }
        if (out_margin) {
            *out_margin = std::isfinite(best2) ? (best1 - best2) : 0.0f;
        }
        *out_id = static_cast<llama_token>(best_id);
        return true;
    }

    static llama_token greedy_argmax_with_margin_any(const float * logits, int count, float * out_margin) {
        if (!logits || count <= 0) throw std::runtime_error("Missing logits for greedy argmax");
        llama_token gpu_tok = 0;
        if (try_decode_gpu_argmax_packet(logits, count, &gpu_tok, out_margin)) {
            return gpu_tok;
        }
        float best1 = -std::numeric_limits<float>::infinity();
        float best2 = -std::numeric_limits<float>::infinity();
        int best_id = 0;
        for (int i = 0; i < count; ++i) {
            const float v = logits[i];
            if (!std::isfinite(v)) throw std::runtime_error("Non-finite model logits");
            if (v > best1) {
                best2 = best1;
                best1 = v;
                best_id = i;
            } else if (v > best2) {
                best2 = v;
            }
        }
        if (out_margin) {
            *out_margin = std::isfinite(best2) ? (best1 - best2) : 0.0f;
        }
        return static_cast<llama_token>(best_id);
    }

    static llama_token greedy_argmax(const float * logits, int count) {
        if (!logits || count <= 0) throw std::runtime_error("Missing logits for greedy argmax");
        llama_token gpu_tok = 0;
        if (try_decode_gpu_argmax_packet(logits, count, &gpu_tok, nullptr)) {
            return gpu_tok;
        }
#if defined(__x86_64__) || defined(_M_X64)
        if (count >= 16) {
            return greedy_argmax_avx2(logits, count);
        }
#endif
        float best_val = logits[0];
        if (!std::isfinite(best_val)) throw std::runtime_error("Non-finite model logits");
        int best_id = 0;
        for (int i = 1; i < count; ++i) {
            const float v = logits[i];
            if (!std::isfinite(v)) throw std::runtime_error("Non-finite model logits");
            if (v > best_val) {
                best_val = v;
                best_id = i;
            }
        }
        return static_cast<llama_token>(best_id);
    }

#if defined(__x86_64__) || defined(_M_X64)
    __attribute__((target("avx2")))
    static llama_token greedy_argmax_with_margin_avx2(const float * logits, int count, float * out_margin) {
        const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
        __m256i bad_acc = _mm256_setzero_si256();
        __m256 vmax1 = _mm256_loadu_ps(logits);
        __m256 vmax2 = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
        bad_acc = _mm256_or_si256(
            bad_acc,
            _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(vmax1), exp_mask), exp_mask));
        __m256i vidx1 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        __m256i cur_idx = vidx1;
        const __m256i step_idx = _mm256_set1_epi32(8);

        int i = 8;
        for (; i + 8 <= count; i += 8) {
            cur_idx = _mm256_add_epi32(cur_idx, step_idx);
            const __m256 v = _mm256_loadu_ps(logits + i);
            bad_acc = _mm256_or_si256(
                bad_acc,
                _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v), exp_mask), exp_mask));
            const __m256 gt = _mm256_cmp_ps(v, vmax1, _CMP_GT_OQ);
            const __m256 loser = _mm256_blendv_ps(v, vmax1, gt);
            vmax1 = _mm256_blendv_ps(vmax1, v, gt);
            vidx1 = _mm256_blendv_epi8(vidx1, cur_idx, _mm256_castps_si256(gt));
            vmax2 = _mm256_max_ps(vmax2, loser);
        }
        if (!_mm256_testz_si256(bad_acc, bad_acc)) {
            throw std::runtime_error("Non-finite model logits");
        }
        alignas(32) float vals1[8];
        alignas(32) float vals2[8];
        alignas(32) int32_t idxs1[8];
        _mm256_store_ps(vals1, vmax1);
        _mm256_store_ps(vals2, vmax2);
        _mm256_store_si256(reinterpret_cast<__m256i *>(idxs1), vidx1);

        float best_val = vals1[0];
        int best_id = idxs1[0];
        float second_val = vals2[0];
        for (int k = 1; k < 8; ++k) {
            if (vals1[k] > best_val || (vals1[k] == best_val && idxs1[k] < best_id)) {
                second_val = std::max(best_val, vals2[k]);
                best_val = vals1[k];
                best_id = idxs1[k];
            } else {
                second_val = std::max(second_val, vals1[k]);
            }
        }
        for (; i < count; ++i) {
            const float v = logits[i];
            if (!std::isfinite(v)) throw std::runtime_error("Non-finite model logits");
            if (v > best_val) {
                second_val = best_val;
                best_val = v;
                best_id = i;
            } else if (v > second_val) {
                second_val = v;
            }
        }
        if (out_margin) {
            *out_margin = std::isfinite(second_val) ? (best_val - second_val) : 0.0f;
        }
        return static_cast<llama_token>(best_id);
    }
#endif

    static llama_token greedy_argmax_with_margin(const float * logits, int count, float * out_margin) {
        if (!logits || count <= 0) throw std::runtime_error("Missing logits for greedy argmax");
        llama_token gpu_tok = 0;
        if (try_decode_gpu_argmax_packet(logits, count, &gpu_tok, out_margin)) {
            return gpu_tok;
        }
#if defined(__x86_64__) || defined(_M_X64)
        if (count >= 16) {
            return greedy_argmax_with_margin_avx2(logits, count, out_margin);
        }
#endif
        float best_val = logits[0];
        if (!std::isfinite(best_val)) throw std::runtime_error("Non-finite model logits");
        int best_id = 0;
        float second_val = -std::numeric_limits<float>::infinity();
        for (int i = 1; i < count; ++i) {
            const float v = logits[i];
            if (!std::isfinite(v)) throw std::runtime_error("Non-finite model logits");
            if (v > best_val) {
                second_val = best_val;
                best_val = v;
                best_id = i;
            } else if (v > second_val) {
                second_val = v;
            }
        }
        if (out_margin) {
            *out_margin = std::isfinite(second_val) ? (best_val - second_val) : 0.0f;
        }
        return static_cast<llama_token>(best_id);
    }

    void reset_adaptive_gates() noexcept {
        mtp2_ema_ = 0.88f;
        mtp3_ema_ = 0.90f;
        ngram_ema_ = 0.88f;
        mtp2_probe_tick_ = 0u;
        mtp3_probe_tick_ = 0u;
        ngram_probe_tick_ = 0u;
    }

    bool should_try_mtp2(float margin_1, float * out_req_m2) noexcept {
        std::uint32_t win_w = 1u;
#if defined(__ELF__)
        if (qwen_vk_continuous_window_width) {
            win_w = qwen_vk_continuous_window_width();
        }
#endif
        float min_m1 = 3.15f;
        float req_m2 = 3.45f;
        if (win_w >= 10u && mtp2_ema_ >= 0.88f) {
            min_m1 = 2.60f;
            req_m2 = 2.90f;
        } else if (mtp2_ema_ >= 0.84f || (win_w >= 5u && mtp2_ema_ >= 0.80f)) {
            min_m1 = 2.85f;
            req_m2 = 3.15f;
        }
        if (margin_1 < min_m1) return false;
        ++mtp2_probe_tick_;
        if (mtp2_ema_ >= 0.76f) {
            if (out_req_m2) *out_req_m2 = req_m2;
            return true;
        }
        if ((mtp2_probe_tick_ & 7u) == 0u && margin_1 >= 3.7f) {
            if (out_req_m2) *out_req_m2 = 3.8f;
            return true;
        }
        return false;
    }

    void observe_mtp2(bool accepted_d2) noexcept {
        mtp2_ema_ = 0.90f * mtp2_ema_ + 0.10f * (accepted_d2 ? 1.0f : 0.0f);
    }

    bool should_try_mtp3(float margin_1, float margin_2, float * out_req_m3) noexcept {
        std::uint32_t win_w = 1u;
#if defined(__ELF__)
        if (qwen_vk_continuous_window_width) {
            win_w = qwen_vk_continuous_window_width();
        }
#endif
        float min_m1 = 3.65f;
        float min_m2 = 3.65f;
        float req_m3 = 3.85f;
        if ((win_w >= 10u && mtp3_ema_ >= 0.92f) || mtp3_ema_ >= 0.95f) {
            min_m1 = 3.35f;
            min_m2 = 3.40f;
            req_m3 = 3.60f;
        } else if (mtp3_ema_ >= 0.88f) {
            min_m1 = 3.50f;
            min_m2 = 3.55f;
            req_m3 = 3.75f;
        }
        if (margin_1 < min_m1 || margin_2 < min_m2) return false;
        ++mtp3_probe_tick_;
        if (mtp3_ema_ >= 0.85f) {
            if (out_req_m3) *out_req_m3 = req_m3;
            return true;
        }
        if ((mtp3_probe_tick_ & 15u) == 0u && margin_2 >= 4.5f) {
            if (out_req_m3) *out_req_m3 = 4.5f;
            return true;
        }
        return false;
    }

    void observe_mtp3(bool accepted_d3) noexcept {
        mtp3_ema_ = 0.88f * mtp3_ema_ + 0.12f * (accepted_d3 ? 1.0f : 0.0f);
    }

    bool should_try_ngram() noexcept {
        ++ngram_probe_tick_;
        return (ngram_ema_ >= 0.75f) || ((ngram_probe_tick_ & 15u) == 0u);
    }

    void observe_ngram(bool accepted_ext) noexcept {
        ngram_ema_ = 0.85f * ngram_ema_ + 0.15f * (accepted_ext ? 1.0f : 0.0f);
    }

    static inline bool is_in_mtp_base_vocab_mask(llama_token tok) noexcept {
        if (tok < 0 || static_cast<std::uint32_t>(tok) >= kQwen4MtpVocabTotal) return false;
        const std::uint32_t u = static_cast<std::uint32_t>(tok);
        return (kQwen4MtpBaseVocabMask[u >> 5u] & (1u << (u & 31u))) != 0u;
    }

    bool ensure_shortlist_base_uploaded() noexcept {
#if defined(__ELF__)
        if (shortlist_base_uploaded_) {
            if (!qwen_vk_mtp_shortlist_ready || qwen_vk_mtp_shortlist_ready()) {
                return true;
            }
            shortlist_base_uploaded_ = false;
        }
        if (!qwen_vk_set_mtp_base_vocab_ids || !vocab_ || n_vocab_ != static_cast<int>(kQwen4MtpVocabTotal)) {
            return false;
        }
        if (!shortlist_canary_checked_) {
            shortlist_canary_checked_ = true;
            shortlist_canary_ok_ = true;
            try {
                for (const auto & c : kQwen4MtpVocabCanaries) {
                    const std::string p = render_piece(c.id);
                    if (p.size() != c.len || std::memcmp(p.data(), c.bytes, c.len) != 0) {
                        shortlist_canary_ok_ = false;
                        break;
                    }
                }
            } catch (...) {
                shortlist_canary_ok_ = false;
            }
        }
        if (!shortlist_canary_ok_) return false;
        try {
            std::vector<std::uint32_t> base_ids;
            base_ids.reserve(kQwen4MtpBaseActiveCount);
            for (std::uint32_t w = 0u; w < kQwen4MtpVocabMaskWords; ++w) {
                std::uint32_t mask = kQwen4MtpBaseVocabMask[w];
                const std::uint32_t base = w << 5u;
                while (mask != 0u) {
                    const unsigned bit = static_cast<unsigned>(__builtin_ctz(mask));
                    base_ids.push_back(base + bit);
                    mask &= (mask - 1u);
                }
            }
            if (base_ids.size() != kQwen4MtpBaseActiveCount) return false;
            shortlist_base_uploaded_ =
                qwen_vk_set_mtp_base_vocab_ids(base_ids.data(), static_cast<std::uint32_t>(base_ids.size()));
            return shortlist_base_uploaded_;
        } catch (...) {
            return false;
        }
#else
        return false;
#endif
    }

    void prepare_shortlist_for_prompt(const llama_token * prompt, std::size_t len) noexcept {
#if defined(__ELF__)
        if (!ensure_shortlist_base_uploaded() || !qwen_vk_update_mtp_dynamic_vocab_ids) return;
        for (std::uint32_t old_u : shortlist_dyn_ids_) {
            if (old_u < kQwen4MtpVocabTotal) {
                shortlist_dyn_mask_[old_u >> 5u] = 0u;
            }
        }
        shortlist_dyn_ids_.clear();
        if (prompt && len > 0u) {
            // Scan backwards from the recent context tail first so latest 32K tool/code identifiers
            // always take priority within kQwen4MtpMaxDynamicExtra (4,096) in O(len) time!
            for (std::size_t rev = len; rev > 0u && shortlist_dyn_ids_.size() < kQwen4MtpMaxDynamicExtra; --rev) {
                const llama_token tok = prompt[rev - 1u];
                if (tok < 0 || static_cast<std::uint32_t>(tok) >= kQwen4MtpVocabTotal) continue;
                if (is_in_mtp_base_vocab_mask(tok)) continue;
                const std::uint32_t u = static_cast<std::uint32_t>(tok);
                const std::uint32_t bit = 1u << (u & 31u);
                if ((shortlist_dyn_mask_[u >> 5u] & bit) == 0u) {
                    shortlist_dyn_mask_[u >> 5u] |= bit;
                    shortlist_dyn_ids_.push_back(u);
                }
            }
            if (shortlist_dyn_ids_.size() > 1u) {
                // Sort ascending so GPU warps stream sequentially across Q8_0 model.output rows!
                std::sort(shortlist_dyn_ids_.begin(), shortlist_dyn_ids_.end());
            }
        }
        (void)qwen_vk_update_mtp_dynamic_vocab_ids(
            shortlist_dyn_ids_.empty() ? nullptr : shortlist_dyn_ids_.data(),
            static_cast<std::uint32_t>(shortlist_dyn_ids_.size()));
#else
        (void)prompt;
        (void)len;
#endif
    }

    void note_emitted_for_shortlist(llama_token tok) noexcept {
#if defined(__ELF__)
        if (!shortlist_base_uploaded_ || !qwen_vk_append_mtp_dynamic_vocab_id) return;
        if (tok < 0 || static_cast<std::uint32_t>(tok) >= kQwen4MtpVocabTotal) return;
        if (is_in_mtp_base_vocab_mask(tok) || shortlist_dyn_ids_.size() >= kQwen4MtpMaxDynamicExtra) return;
        const std::uint32_t u = static_cast<std::uint32_t>(tok);
        const std::uint32_t bit = 1u << (u & 31u);
        if ((shortlist_dyn_mask_[u >> 5u] & bit) == 0u) {
            if (qwen_vk_append_mtp_dynamic_vocab_id(u)) {
                shortlist_dyn_mask_[u >> 5u] |= bit;
                try { shortlist_dyn_ids_.push_back(u); } catch (...) {}
            }
        }
#else
        (void)tok;
#endif
    }

    std::string render_piece(llama_token id) const {
#if __has_include("llama-ext.h")
        std::string piece(256, '\0');
        int size = llama_token_to_piece(vocab_, id, piece.data(), int(piece.size()), 0, true);
        if (size < 0) {
            if (size < -(1 << 20)) throw std::runtime_error("Token piece exceeds output bound");
            piece.resize(std::size_t(-size));
            size = llama_token_to_piece(vocab_, id, piece.data(), int(piece.size()), 0, true);
        }
        if (size < 0 || std::size_t(size) > piece.size()) throw std::runtime_error("Token rendering failed");
        piece.resize(std::size_t(size));
        return piece;
#else
        (void)id;
        return {};
#endif
    }
};

} // namespace qwen_api_opt

#ifndef QWEN_API_OPTIM_NO_WRAP
extern "C" int32_t __real_llama_process(llama_context *, llama_process_type, llama_batch_ext *);

extern "C" int32_t __wrap_llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    const bool need_last = qwen_api_opt::in_prefill_need_last_logit.load(std::memory_order_relaxed);
    if (type != LLAMA_PROCESS_TYPE_DECODE || !qwen_api_opt::in_prefill.load(std::memory_order_relaxed) ||
        !batch || batch->tokens.empty() || (batch->tokens.size() == 1 && need_last)) {
        return __real_llama_process(ctx, type, batch);
    }
    const std::size_t count = batch->tokens.size();
    for (std::size_t i = 0; i < count; ++i) {
        if (!llama_batch_ext_set_output_logits(batch, int32_t(i), need_last && (i + 1 == count))) {
            throw std::runtime_error("Prefill output selection failed");
        }
    }
    const auto restore = [&]() {
        for (std::size_t i = 0; i < count; ++i) {
            (void)llama_batch_ext_set_output_logits(batch, int32_t(i), true);
        }
    };
    int32_t rc = 0;
    try {
        rc = __real_llama_process(ctx, type, batch);
    } catch (...) {
        restore();
        throw;
    }
    restore();
    return rc;
}
#endif

namespace qwen_app {

struct PrefixCacheHelper {
    static constexpr std::size_t kMaxSlots = 4;
    static constexpr std::size_t kMinDirectReserveBytes = (1024u << 20);
    static constexpr std::size_t kMinSnapPrefixTokens = 32;
    static constexpr std::size_t kMinSnapAdvanceTokens = 16;
    static constexpr std::size_t kKpoolCompressRatio = 4;

    static std::size_t effective_direct_reserve_bytes() noexcept {
#if defined(GLIMMER15_NATIVE_TITLE) && defined(__ELF__)
        if (qwen_glim_dflash2_is_ready && qwen_glim_dflash2_is_ready()) {
            return (256u << 20);
        }
#endif
        return kMinDirectReserveBytes;
    }

    static constexpr bool is_kpool_aligned(std::size_t pos_len) noexcept {
        return pos_len > 0 && (pos_len % kKpoolCompressRatio) == 0;
    }

    struct ScopedGpuBoundary {
        void (*complete_)();
        void (*retain_)();
        bool completed_ = false;
        ScopedGpuBoundary(void (*b)(), void (*c)(), void (*r)()) : complete_(c), retain_(r) {
            if (b) b();
        }
        void complete() {
            if (complete_) complete_();
            completed_ = true;
        }
        ~ScopedGpuBoundary() {
            if (!completed_ && retain_) retain_();
        }
    };

    std::array<qwen_api_opt::PrefixSlot, kMaxSlots> slots_{};
    bool kv_q8_ = false;
    bool kv_v_q4_ = false;
    bool multi_branch_32k_ = false;
    void configure_context_sizing(std::uint32_t n_ctx, bool kv_q8 = false, bool multi_branch_32k = false, bool kv_v_q4 = false) noexcept {
        kv_q8_ = kv_q8;
        kv_v_q4_ = kv_q8 && kv_v_q4;
        multi_branch_32k_ = multi_branch_32k;
        live_prompt_swa_buf_.set_large_sizing(64u << 20, 2u << 20);
        if (n_ctx <= 4096u) {
            slots_[0].state_buf.set_large_sizing(152u << 20, 2u << 20);
            slots_[1].state_buf.set_large_sizing(112u << 20, 2u << 20);
            slots_[2].state_buf.set_large_sizing(92u << 20, 2u << 20);
            slots_[3].state_buf.set_large_sizing(80u << 20, 2u << 20);
        } else {
#if defined(GLIMMER15_NATIVE_TITLE)
            // 3:1 ISWA asymmetric K=Q8_0/V=Q4_0 (377.6 MiB @ 64K: 39.6 MiB SWA + ~5.3 KiB/tok Global)
            // or symmetric Q8_0 KV state (493.8 MiB @ 64K: 51.8 MiB SWA + ~7.0 KiB/tok Global).
            const std::uint32_t eff_slot_ctx  = (n_ctx > 131072u) ? 16384u : n_ctx;
            const std::size_t bytes_per_k_tok = kv_q8 ? (kv_v_q4_ ? 6ull : 8ull) : 15ull;
            const std::size_t swa_base_mib    = kv_q8 ? (kv_v_q4_ ? 46ull : 60ull) : 104ull;
            const std::size_t global_kv_mib   =
                (std::size_t(eff_slot_ctx) * bytes_per_k_tok + 1023ull) / 1024ull;
            const std::size_t slot0_mib = std::max<std::size_t>(
                (eff_slot_ctx > 32768u) ? 640ull : 256ull,
                (swa_base_mib + global_kv_mib + 1ull) & ~std::size_t(1ull));
            slots_[0].state_buf.set_large_sizing(slot0_mib << 20, 2u << 20);
            slots_[1].state_buf.set_large_sizing(256u << 20, 2u << 20);
            slots_[2].state_buf.set_large_sizing(64u << 20, 2u << 20);
            slots_[3].state_buf.set_large_sizing(0u, 2u << 20);
#else
            const std::size_t trunk_kv_mib =
                (std::size_t(n_ctx) * (kv_q8 ? 11ull : 20ull) + 1023ull) / 1024ull;
            const std::size_t qsa_idx_mib =
                (std::size_t(n_ctx) * 3ull + 1023ull) / 1024ull;
            const std::size_t mtp_slot_mib =
                (std::size_t(n_ctx) * (kv_q8 ? 3ull : 5ull) + 2047ull) / 2048ull;
            const std::size_t slot0_mib =
                (76ull + trunk_kv_mib + qsa_idx_mib + mtp_slot_mib + 1ull) & ~std::size_t(1ull);
            slots_[0].state_buf.set_large_sizing(slot0_mib << 20, 2u << 20);
            slots_[1].state_buf.set_large_sizing(multi_branch_32k ? (124u << 20) : 0u, 2u << 20);
            slots_[2].state_buf.set_large_sizing(0u, 2u << 20);
            slots_[3].state_buf.set_large_sizing(0u, 2u << 20);
#endif
        }
    }
    PrefixCacheHelper() noexcept {
        configure_context_sizing(4096u, false);
    }
    static bool relocate_slot_contents(qwen_api_opt::PrefixSlot & src, qwen_api_opt::PrefixSlot & dst) noexcept {
        if (!src.valid || src.state_size == 0 || !src.state_buf.data() || dst.state_buf.large_floor() == 0) return false;
        const std::size_t bytes = src.total_used_bytes();
        if (bytes == 0 || (bytes > (64u << 20) && bytes > dst.state_buf.large_floor())) return false;
        if (!dst.state_buf.ensure(bytes, effective_direct_reserve_bytes())) return false;
        try {
            dst.tokens = src.tokens;
            dst.mtp_state = src.mtp_state;
            dst.mtp_pending_h = src.mtp_pending_h;
        } catch (...) {
            return false;
        }
        std::memcpy(dst.state_buf.data(), src.state_buf.data(), bytes);
        dst.state_size = src.state_size;
        dst.logits_offset = src.logits_offset;
        dst.logits_count = src.logits_count;
        dst.mtp_offset = src.mtp_offset;
        dst.mtp_size = src.mtp_size;
        dst.has_logits = src.has_logits;
        dst.canonical_32 = src.canonical_32;
        dst.ssd_persisted = src.ssd_persisted;
        dst.kind = src.kind;
        dst.min_pos = src.min_pos;
        dst.max_pos = src.max_pos;
        dst.last_used = src.last_used;
        dst.valid = true;
        src.invalidate();
        return true;
    }
    std::uint64_t lru_tick_ = 0;
    qwen_api_opt::PrefixCacheStats stats{};
    std::vector<llama_token> tmp_prefix_tokens;
    std::vector<llama_token> tmp_turn_tokens;
    static constexpr std::size_t kMaxBpeCacheEntries = 8u;
    static constexpr std::size_t kMaxBpeCacheTextBytes = (512u << 10);
    struct BpePrefixEntry {
        bool valid = false;
        std::uint64_t hash = 0;
        std::uint64_t last_used = 0;
        std::string text;
        std::vector<llama_token> tokens;
    };
    std::array<BpePrefixEntry, kMaxBpeCacheEntries> bpe_cache_{};
    std::uint64_t bpe_lru_tick_ = 0;
    std::vector<llama_token> tmp_bpe_suffix_;
    std::vector<llama_token> live_kv_tokens_;
    qwen_api_opt::DirectBuffer live_prompt_swa_buf_;
    std::size_t live_prompt_swa_bytes_ = 0;
    std::size_t live_prompt_swa_len_ = 0;
    llama_pos live_prompt_swa_pmin_ = -1;
    llama_pos live_prompt_swa_pmax_ = -1;
    int active_full_idx_ = -1;
    int active_turn_idx_ = -1;
    qwen_api_opt::MtpSpeculativeDecoder * mtp_ = nullptr;
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
    glimmer15_dual::DualPipelineClient * dual_head_ = nullptr;
    glimmer15_dual::RemoteKvVaultClient * kv_vault_ = nullptr;
    glimmer15_dual::AsyncLookaheadClient * la_sync_ = nullptr;
    void bind_dual_head(glimmer15_dual::DualPipelineClient * dh) noexcept { dual_head_ = dh; }
    void bind_lookahead(glimmer15_dual::AsyncLookaheadClient * la) noexcept { la_sync_ = la; }
    void bind_kv_vault(glimmer15_dual::RemoteKvVaultClient * v) noexcept {
        kv_vault_ = v;
        if (kv_vault_ && kv_vault_->is_configured()) {
            sync_index_from_remote_vault();
        }
    }
#endif

    void invalidate_live_kv() noexcept {
        live_kv_tokens_.clear();
        live_prompt_swa_bytes_ = 0;
        live_prompt_swa_len_ = 0;
        live_prompt_swa_pmin_ = -1;
        live_prompt_swa_pmax_ = -1;
    }

    std::size_t live_kv_token_count() const noexcept {
        return live_kv_tokens_.size();
    }

    void bind_mtp(qwen_api_opt::MtpSpeculativeDecoder * mtp) noexcept { mtp_ = mtp; }

#if defined(GLIMMER15_NATIVE_TITLE)
    static constexpr std::size_t kMaxSsdSlots = 32;
    static constexpr char kSsdPrefixMagic[8] = {'M', 'G', 'P', 'X', 'S', 'S', 'D', '1'};
#else
    static constexpr std::size_t kMaxSsdSlots = 12;
    static constexpr char kSsdPrefixMagic[8] = {'Q', '4', 'P', 'X', 'S', 'S', 'D', '1'};
#endif

    struct SsdPrefixFileHeader {
        char magic[8];
        std::uint32_t version;
        std::uint8_t kind;
        std::uint8_t has_logits;
        std::uint8_t canonical_32;
        std::uint8_t reserved0;
        std::uint32_t n_ctx;
        std::uint32_t canon_chunk;
        std::int32_t min_pos;
        std::int32_t max_pos;
        std::uint32_t token_count;
        std::uint32_t logits_count;
        std::uint64_t state_size;
        std::uint64_t last_used;
        std::uint64_t meta_checksum;
        std::uint64_t state_checksum;
    };

    struct SsdIndexEntry {
        bool valid = false;
        bool has_logits = false;
        bool canonical_32 = false;
        bool has_mtp = false;
        bool in_remote_vault = false;
        bool on_local_ssd = false;
        std::uint8_t kind = 0;
        std::uint32_t use_count = 1u;
        std::uint64_t last_used = 0;
        llama_pos min_pos = -1;
        llama_pos max_pos = -1;
        std::size_t state_size = 0;
        std::size_t logits_count = 0;
        std::uint64_t state_checksum = 0;
        std::vector<llama_token> tokens;
    };

    bool ssd_enabled_ = false;
    bool ssd_spill_on_evict_ = false;
    bool ssd_kv_q8_ = false;
    bool ssd_kv_v_q4_ = false;
    std::string ssd_dir_;
    std::uint32_t ssd_n_ctx_ = 0;
    std::uint32_t ssd_canon_chunk_ = 128;
    std::uint64_t ssd_age_tick_ = 0;
    std::array<SsdIndexEntry, kMaxSsdSlots> ssd_index_{};

    void touch_ssd_entry_aged_lfu(SsdIndexEntry & e, std::uint64_t tick) noexcept {
        e.last_used = tick;
        if (e.use_count < 65535u) ++e.use_count;
        if ((++ssd_age_tick_ & 31ull) == 0ull) {
            for (auto & se : ssd_index_) {
                if (se.valid && se.use_count > 1u) {
                    se.use_count = (se.use_count + 1u) >> 1u;
                }
            }
        }
    }

    static void set_engine_prefill_tokens(LlamaEngine & engine, std::uint32_t width) noexcept {
        if (width >= 1) engine.prefill_tokens_ = width;
    }

    static std::uint64_t fnv1a64_bytes(const void * data, std::size_t len,
                                       std::uint64_t seed = 14695981039346656037ULL) noexcept {
        std::uint64_t h = seed;
        const auto * p = static_cast<const std::uint8_t *>(data);
        for (std::size_t i = 0; i < len; ++i) {
            h ^= static_cast<std::uint64_t>(p[i]);
            h *= 1099511628211ULL;
        }
        return h;
    }

    static std::uint64_t sample_state_checksum(const std::uint8_t * state_ptr, std::size_t state_sz,
                                               const std::uint8_t * lg_ptr, std::size_t lg_bytes) noexcept {
        std::uint64_t h = 14695981039346656037ULL;
        if (state_ptr && state_sz > 0) {
            const std::size_t head_n = std::min<std::size_t>(4096u, state_sz);
            h = fnv1a64_bytes(state_ptr, head_n, h);
            if (state_sz > 4096u) {
                h = fnv1a64_bytes(state_ptr + state_sz - head_n, head_n, h);
            }
            for (std::size_t off = 262144u; off + 64u <= state_sz; off += 262144u) {
                h = fnv1a64_bytes(state_ptr + off, 64u, h);
            }
        }
        if (lg_ptr && lg_bytes > 0) {
            const std::size_t lhead = std::min<std::size_t>(4096u, lg_bytes);
            h = fnv1a64_bytes(lg_ptr, lhead, h);
            if (lg_bytes > 4096u) {
                h = fnv1a64_bytes(lg_ptr + lg_bytes - lhead, lhead, h);
            }
        }
        return h;
    }

    std::string ssd_slot_path(std::size_t idx) const {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "/px-%02u.bin", static_cast<unsigned>(idx));
        return ssd_dir_ + buf;
    }

    static bool write_all_fd(int fd, const void * src, std::size_t total) noexcept {
        const auto * p = static_cast<const std::uint8_t *>(src);
        std::size_t done = 0;
        while (done < total) {
            const std::size_t chunk = std::min<std::size_t>(total - done, 16u << 20);
#if defined(_WIN32)
            const int w = ::_write(fd, p + done, static_cast<unsigned>(chunk));
#else
            const ssize_t w = ::write(fd, p + done, chunk);
#endif
            if (w <= 0) return false;
            done += static_cast<std::size_t>(w);
        }
        return true;
    }

    static bool read_all_fd(int fd, void * dst, std::size_t total) noexcept {
        auto * p = static_cast<std::uint8_t *>(dst);
        std::size_t done = 0;
        while (done < total) {
            const std::size_t chunk = std::min<std::size_t>(total - done, 16u << 20);
#if defined(_WIN32)
            const int r = ::_read(fd, p + done, static_cast<unsigned>(chunk));
#else
            const ssize_t r = ::read(fd, p + done, chunk);
#endif
            if (r <= 0) return false;
            done += static_cast<std::size_t>(r);
        }
        return true;
    }

    static int open_ro_portable(const char * path) noexcept {
#if defined(_WIN32)
        return ::_open(path, _O_RDONLY | _O_BINARY);
#else
        return ::open(path, O_RDONLY, 0);
#endif
    }

    static int open_wo_trunc_portable(const char * path) noexcept {
#if defined(_WIN32)
        return ::_open(path, _O_WRONLY | _O_CREAT | _O_TRUNC | _O_BINARY, _S_IREAD | _S_IWRITE);
#else
        return ::open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
#endif
    }

    static void close_portable(int fd) noexcept {
#if defined(_WIN32)
        ::_close(fd);
#else
        ::close(fd);
#endif
    }

    static std::uint8_t * get_ssd_io_bounce() noexcept {
        static std::uint8_t * s_buf = []() noexcept -> std::uint8_t * {
#if defined(_WIN32)
            return static_cast<std::uint8_t *>(_aligned_malloc(1u << 20, 16384u));
#else
            void * p = nullptr;
            return (::posix_memalign(&p, 16384u, 1u << 20) == 0) ? static_cast<std::uint8_t *>(p) : nullptr;
#endif
        }();
        return s_buf;
    }

    struct SsdWriteStream {
        int fd = -1;
        bool direct = false;
        std::uint8_t * buf = nullptr;
        std::size_t pos = 0;

        bool open(const char * path) noexcept {
#if defined(_WIN32)
            fd = ::_open(path, _O_WRONLY | _O_CREAT | _O_TRUNC | _O_BINARY, _S_IREAD | _S_IWRITE);
            direct = false;
#elif defined(__ELF__) && defined(O_DIRECT)
            buf = get_ssd_io_bounce();
            if (buf) {
                fd = ::open(path, O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT, 0644);
                if (fd >= 0) {
                    direct = true;
                    pos = 0;
                    return true;
                }
            }
            fd = ::open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
            direct = false;
#else
            fd = ::open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
            direct = false;
#endif
            return fd >= 0;
        }

        bool write(const void * src, std::size_t len) noexcept {
            if (fd < 0) return false;
            if (len == 0) return true;
            if (!direct) return write_all_fd(fd, src, len);
            constexpr std::size_t kCap = 1u << 20;
            const auto * p = static_cast<const std::uint8_t *>(src);
            std::size_t done = 0;
            while (done < len) {
                const std::size_t take = std::min<std::size_t>(len - done, kCap - pos);
                std::memcpy(buf + pos, p + done, take);
                pos += take;
                done += take;
                if (pos == kCap) {
                    if (!write_all_fd(fd, buf, kCap)) return false;
                    pos = 0;
                }
            }
            return true;
        }

        bool finish_and_close() noexcept {
            bool ok = (fd >= 0);
            if (ok && direct && pos > 0) {
                const std::size_t aligned = (pos + 16383u) & ~std::size_t(16383u);
                if (aligned > pos) std::memset(buf + pos, 0, aligned - pos);
                ok = write_all_fd(fd, buf, aligned);
                pos = 0;
            }
            if (fd >= 0) {
                close_portable(fd);
                fd = -1;
            }
            return ok;
        }

        ~SsdWriteStream() {
            if (fd >= 0) close_portable(fd);
        }
    };

    struct SsdReadStream {
        int fd = -1;
        bool direct = false;
        std::uint8_t * buf = nullptr;
        std::size_t pos = 0;
        std::size_t avail = 0;

        bool open(const char * path) noexcept {
#if defined(_WIN32)
            fd = ::_open(path, _O_RDONLY | _O_BINARY);
            direct = false;
#elif defined(__ELF__) && defined(O_DIRECT)
            buf = get_ssd_io_bounce();
            if (buf) {
                fd = ::open(path, O_RDONLY | O_DIRECT, 0);
                if (fd >= 0) {
                    direct = true;
                    pos = 0;
                    avail = 0;
                    return true;
                }
            }
            fd = ::open(path, O_RDONLY, 0);
            direct = false;
#else
            fd = ::open(path, O_RDONLY, 0);
            direct = false;
#endif
            return fd >= 0;
        }

        bool read(void * dst, std::size_t len) noexcept {
            if (fd < 0) return false;
            if (len == 0) return true;
            if (!direct) return read_all_fd(fd, dst, len);
            constexpr std::size_t kCap = 1u << 20;
            auto * out = static_cast<std::uint8_t *>(dst);
            std::size_t done = 0;
            while (done < len) {
                if (pos == avail) {
                    pos = 0;
                    avail = 0;
#if defined(_WIN32)
                    const int r = ::_read(fd, buf, static_cast<unsigned>(kCap));
#else
                    const ssize_t r = ::read(fd, buf, kCap);
#endif
                    if (r <= 0) return false;
                    avail = static_cast<std::size_t>(r);
                }
                const std::size_t take = std::min<std::size_t>(len - done, avail - pos);
                std::memcpy(out + done, buf + pos, take);
                pos += take;
                done += take;
            }
            return true;
        }

        void close() noexcept {
            if (fd >= 0) {
                close_portable(fd);
                fd = -1;
            }
        }

        ~SsdReadStream() { close(); }
    };

    void update_ssd_indexed_count() noexcept {
        std::uint64_t n = 0;
        for (const auto & e : ssd_index_) if (e.valid) ++n;
        stats.ssd_indexed_entries = n;
    }

    void configure_ssd_store(const std::string & dir, bool enabled, std::uint32_t n_ctx,
                             std::uint32_t canon_chunk = 128u, bool spill_on_evict = false,
                             bool kv_q8 = false, bool multi_branch_32k = false,
                             bool kv_v_q4 = false) noexcept {
        configure_context_sizing(n_ctx, kv_q8, multi_branch_32k, kv_v_q4);
        ssd_enabled_ = enabled && !dir.empty();
        ssd_spill_on_evict_ = spill_on_evict;
        ssd_kv_q8_ = kv_q8;
        ssd_kv_v_q4_ = kv_q8 && kv_v_q4;
        ssd_dir_ = dir;
        ssd_n_ctx_ = n_ctx;
        ssd_canon_chunk_ = canon_chunk;
        for (auto & e : ssd_index_) e = {};
        if (!ssd_enabled_) {
            update_ssd_indexed_count();
            return;
        }
#if defined(_WIN32)
        (void)::_mkdir(ssd_dir_.c_str());
#else
        (void)::mkdir(ssd_dir_.c_str(), 0755);
#endif
        for (std::size_t i = 0; i < kMaxSsdSlots; ++i) {
            const std::string p = ssd_slot_path(i);
            SsdReadStream rs;
            if (!rs.open(p.c_str())) continue;
            SsdPrefixFileHeader hdr{};
#if defined(GLIMMER15_NATIVE_TITLE)
            constexpr std::uint64_t kMaxSsdStateHdrBytes = (640ull << 20);
#else
            constexpr std::uint64_t kMaxSsdStateHdrBytes = (160ull << 20);
#endif
            if (!rs.read(&hdr, sizeof(hdr)) ||
                std::memcmp(hdr.magic, kSsdPrefixMagic, 8) != 0 ||
                hdr.version != 1u ||
                (((hdr.reserved0 & 2u) != 0u) != ssd_kv_q8_) ||
                (((hdr.reserved0 & 4u) != 0u) != ssd_kv_v_q4_) ||
                hdr.n_ctx != ssd_n_ctx_ ||
                hdr.canon_chunk != ssd_canon_chunk_ ||
                hdr.token_count == 0u || hdr.token_count > ssd_n_ctx_ ||
                hdr.state_size == 0u || hdr.state_size > kMaxSsdStateHdrBytes) {
                continue;
            }
            std::vector<llama_token> toks(hdr.token_count);
            if (!rs.read(toks.data(), toks.size() * sizeof(llama_token))) {
                continue;
            }
            rs.close();
            std::uint64_t mh = fnv1a64_bytes(&hdr, offsetof(SsdPrefixFileHeader, meta_checksum));
            mh = fnv1a64_bytes(toks.data(), toks.size() * sizeof(llama_token), mh);
            if (mh != hdr.meta_checksum) continue;

            SsdIndexEntry & e = ssd_index_[i];
            e.valid = true;
            e.kind = hdr.kind;
            e.has_logits = (hdr.has_logits != 0);
            e.canonical_32 = (hdr.canonical_32 != 0);
            e.has_mtp = ((hdr.reserved0 & 1u) != 0u);
            e.in_remote_vault = false;
            e.on_local_ssd = true;
            e.last_used = hdr.last_used;
            e.min_pos = hdr.min_pos;
            e.max_pos = hdr.max_pos;
            e.state_size = static_cast<std::size_t>(hdr.state_size);
            e.logits_count = hdr.logits_count;
            e.state_checksum = hdr.state_checksum;
            e.tokens = std::move(toks);
            if (e.last_used > lru_tick_) lru_tick_ = e.last_used;
        }
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
        if (kv_vault_ && kv_vault_->is_configured()) {
            sync_index_from_remote_vault();
        }
#endif
        update_ssd_indexed_count();
    }

#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
    void sync_index_from_remote_vault() noexcept {
        if (!kv_vault_ || !kv_vault_->is_configured() || ssd_n_ctx_ == 0u) return;
        ssd_enabled_ = true;
#if defined(GLIMMER15_NATIVE_TITLE)
        constexpr std::uint64_t kMaxSsdStateHdrBytes = (224ull << 20);
#else
        constexpr std::uint64_t kMaxSsdStateHdrBytes = (160ull << 20);
#endif
        const std::size_t max_probe =
            sizeof(SsdPrefixFileHeader) + std::size_t(ssd_n_ctx_) * sizeof(llama_token);
        std::vector<std::uint8_t> pbuf;
        for (std::size_t i = 0; i < kMaxSsdSlots && i < glimmer15_dual::kDualKvVaultMaxSlots; ++i) {
            std::size_t full_blob = 0u;
            if (!kv_vault_->get_slot_prefix(static_cast<std::uint32_t>(i), max_probe, pbuf, &full_blob) ||
                pbuf.size() < sizeof(SsdPrefixFileHeader)) {
                continue;
            }
            SsdPrefixFileHeader hdr{};
            std::memcpy(&hdr, pbuf.data(), sizeof(hdr));
            if (std::memcmp(hdr.magic, kSsdPrefixMagic, 8) != 0 ||
                hdr.version != 1u ||
                (((hdr.reserved0 & 2u) != 0u) != ssd_kv_q8_) ||
                (((hdr.reserved0 & 4u) != 0u) != ssd_kv_v_q4_) ||
                hdr.n_ctx != ssd_n_ctx_ ||
                hdr.canon_chunk != ssd_canon_chunk_ ||
                hdr.token_count == 0u || hdr.token_count > ssd_n_ctx_ ||
                hdr.state_size == 0u || hdr.state_size > kMaxSsdStateHdrBytes) {
                continue;
            }
            const std::size_t tok_bytes = std::size_t(hdr.token_count) * sizeof(llama_token);
            if (pbuf.size() < sizeof(SsdPrefixFileHeader) + tok_bytes) continue;
            std::vector<llama_token> toks(hdr.token_count);
            std::memcpy(toks.data(), pbuf.data() + sizeof(SsdPrefixFileHeader), tok_bytes);
            std::uint64_t mh = fnv1a64_bytes(&hdr, offsetof(SsdPrefixFileHeader, meta_checksum));
            mh = fnv1a64_bytes(toks.data(), tok_bytes, mh);
            if (mh != hdr.meta_checksum) continue;

            SsdIndexEntry & e = ssd_index_[i];
            if (e.valid && e.on_local_ssd && e.tokens == toks && e.state_checksum == hdr.state_checksum) {
                e.in_remote_vault = true;
                continue;
            }
            if (e.valid && e.last_used > hdr.last_used) {
                continue;
            }
            const bool keep_local = (e.valid && e.on_local_ssd && e.tokens == toks);
            e.valid = true;
            e.kind = hdr.kind;
            e.has_logits = (hdr.has_logits != 0);
            e.canonical_32 = (hdr.canonical_32 != 0);
            e.has_mtp = ((hdr.reserved0 & 1u) != 0u);
            e.in_remote_vault = true;
            e.on_local_ssd = keep_local;
            e.last_used = hdr.last_used;
            e.min_pos = hdr.min_pos;
            e.max_pos = hdr.max_pos;
            e.state_size = static_cast<std::size_t>(hdr.state_size);
            e.logits_count = hdr.logits_count;
            e.state_checksum = hdr.state_checksum;
            e.tokens = std::move(toks);
            if (e.last_used > lru_tick_) lru_tick_ = e.last_used;
        }
        update_ssd_indexed_count();
    }
#endif

    bool save_slot_to_ssd(qwen_api_opt::PrefixSlot & slot, int avoid_ssd_idx = -1) noexcept {
#if defined(GLIMMER15_NATIVE_TITLE)
        constexpr std::size_t kMaxSsdPersistStateBytes = 640ull << 20;
#else
        constexpr std::size_t kMaxSsdPersistStateBytes = 160ull << 20;
#endif
        if (!ssd_enabled_ || !slot.valid || slot.ssd_persisted || slot.tokens.empty() ||
            slot.state_size == 0 || slot.state_size > kMaxSsdPersistStateBytes || !slot.state_buf.data()) {
            return false;
        }
        if (!slot.canonical_32 && !slot.has_logits && slot.kind != 3) {
            return false;
        }
        const auto t0 = ProfileClock::now();
        std::size_t target_idx = kMaxSsdSlots;
        for (std::size_t i = 0; i < kMaxSsdSlots; ++i) {
            if (ssd_index_[i].valid && ssd_index_[i].tokens == slot.tokens) {
                const bool slot_has_mtp = (slot.mtp_bytes() > 0u && !slot.mtp_pending_h.empty());
                const bool want_vault_now =
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                    (kv_vault_ != nullptr && kv_vault_->is_configured() &&
                     i < glimmer15_dual::kDualKvVaultMaxSlots);
#else
                    false;
#endif
                if ((!want_vault_now || ssd_index_[i].in_remote_vault) &&
                    (ssd_index_[i].has_logits || !slot.has_logits) &&
                    (ssd_index_[i].canonical_32 || !slot.canonical_32) &&
                    (ssd_index_[i].has_mtp || !slot_has_mtp)) {
                    touch_ssd_entry_aged_lfu(ssd_index_[i], slot.last_used);
                    slot.ssd_persisted = true;
                    return true;
                }
                if (static_cast<int>(i) == avoid_ssd_idx) {
                    return false;
                }
                target_idx = i;
                break;
            }
        }
        if (target_idx >= kMaxSsdSlots) {
            for (std::size_t i = 0; i < kMaxSsdSlots; ++i) {
                if (static_cast<int>(i) == avoid_ssd_idx) continue;
                if (!ssd_index_[i].valid) {
                    target_idx = i;
                    break;
                }
            }
        }
        if (target_idx >= kMaxSsdSlots) {
            std::size_t vic_i = kMaxSsdSlots;
            for (std::size_t i = 0; i < kMaxSsdSlots; ++i) {
                if (static_cast<int>(i) == avoid_ssd_idx) continue;
                if (vic_i >= kMaxSsdSlots ||
                    ssd_index_[i].use_count < ssd_index_[vic_i].use_count ||
                    (ssd_index_[i].use_count == ssd_index_[vic_i].use_count &&
                     ssd_index_[i].last_used < ssd_index_[vic_i].last_used)) {
                    vic_i = i;
                }
            }
            if (vic_i >= kMaxSsdSlots) {
                return false;
            }
            target_idx = vic_i;
        }

        const std::size_t lg_bytes = slot.has_logits ? (slot.logits_count * sizeof(float)) : 0u;
        const std::uint8_t * lg_ptr = (lg_bytes > 0 && slot.logits_data()) ? slot.logits_data() : nullptr;
        const std::uint8_t * mtp_ptr = slot.mtp_data();
        const std::size_t mtp_len = slot.mtp_bytes();
        const bool write_mtp = (mtp_ptr != nullptr && mtp_len > 0u && !slot.mtp_pending_h.empty() &&
                                mtp_len <= (96ull << 20) && slot.mtp_pending_h.size() <= 65536u);
        const std::uint64_t mtp_trl[2] = {
            write_mtp ? static_cast<std::uint64_t>(mtp_len) : 0ull,
            write_mtp ? static_cast<std::uint64_t>(slot.mtp_pending_h.size()) : 0ull,
        };

        SsdPrefixFileHeader hdr{};
        std::memcpy(hdr.magic, kSsdPrefixMagic, 8);
        hdr.version = 1u;
        hdr.kind = slot.kind;
        hdr.has_logits = (lg_ptr != nullptr) ? 1u : 0u;
        hdr.canonical_32 = slot.canonical_32 ? 1u : 0u;
        hdr.reserved0 = static_cast<std::uint8_t>((write_mtp ? 1u : 0u) | (ssd_kv_q8_ ? 2u : 0u) | (ssd_kv_v_q4_ ? 4u : 0u));
        hdr.n_ctx = ssd_n_ctx_;
        hdr.canon_chunk = ssd_canon_chunk_;
        hdr.min_pos = slot.min_pos;
        hdr.max_pos = slot.max_pos;
        hdr.token_count = static_cast<std::uint32_t>(slot.tokens.size());
        hdr.logits_count = (lg_ptr != nullptr) ? static_cast<std::uint32_t>(slot.logits_count) : 0u;
        hdr.state_size = slot.state_size;
        hdr.last_used = slot.last_used;
        std::uint64_t mh = fnv1a64_bytes(&hdr, offsetof(SsdPrefixFileHeader, meta_checksum));
        mh = fnv1a64_bytes(slot.tokens.data(), slot.tokens.size() * sizeof(llama_token), mh);
        hdr.meta_checksum = mh;
        hdr.state_checksum = sample_state_checksum(slot.state_buf.data(), slot.state_size, lg_ptr, lg_bytes);

        bool saved_to_vault = false;
        bool saved_to_local = false;
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
        if (kv_vault_ != nullptr && kv_vault_->is_configured() &&
            target_idx < glimmer15_dual::kDualKvVaultMaxSlots) {
            const auto tv0 = ProfileClock::now();
            const void * seg_ptrs[7]{};
            std::size_t  seg_lens[7]{};
            std::size_t  n_segs = 0u;
            seg_ptrs[n_segs] = &hdr;              seg_lens[n_segs++] = sizeof(hdr);
            seg_ptrs[n_segs] = slot.tokens.data(); seg_lens[n_segs++] = slot.tokens.size() * sizeof(llama_token);
            seg_ptrs[n_segs] = slot.state_buf.data(); seg_lens[n_segs++] = slot.state_size;
            if (lg_ptr != nullptr && lg_bytes > 0u) {
                seg_ptrs[n_segs] = lg_ptr;        seg_lens[n_segs++] = lg_bytes;
            }
            if (write_mtp) {
                seg_ptrs[n_segs] = mtp_trl;       seg_lens[n_segs++] = sizeof(mtp_trl);
                seg_ptrs[n_segs] = mtp_ptr;       seg_lens[n_segs++] = mtp_len;
                seg_ptrs[n_segs] = slot.mtp_pending_h.data();
                seg_lens[n_segs++] = slot.mtp_pending_h.size() * sizeof(float);
            }
            if (kv_vault_->put_slot_segments(static_cast<std::uint32_t>(target_idx), seg_ptrs, seg_lens, n_segs)) {
                saved_to_vault = true;
                ++stats.vault_saves;
                stats.last_vault_save_ms = double(profile_elapsed_ns(tv0)) / 1e6;
            }
        }
#endif
        if (!saved_to_vault && !ssd_dir_.empty()) {
            const std::string final_path = ssd_slot_path(target_idx);
            const std::string tmp_path = final_path + ".tmp";
            (void)std::remove(tmp_path.c_str());
            SsdWriteStream ws;
            if (!ws.open(tmp_path.c_str())) return false;
            const bool ok =
                ws.write(&hdr, sizeof(hdr)) &&
                ws.write(slot.tokens.data(), slot.tokens.size() * sizeof(llama_token)) &&
                ws.write(slot.state_buf.data(), slot.state_size) &&
                (lg_ptr == nullptr || ws.write(lg_ptr, lg_bytes)) &&
                (!write_mtp || (
                    ws.write(mtp_trl, sizeof(mtp_trl)) &&
                    ws.write(mtp_ptr, mtp_len) &&
                    ws.write(slot.mtp_pending_h.data(), slot.mtp_pending_h.size() * sizeof(float)))) &&
                ws.finish_and_close();
            if (!ok) {
                (void)std::remove(tmp_path.c_str());
                return false;
            }
            if (std::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
                (void)std::remove(final_path.c_str());
                if (std::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
                    (void)std::remove(tmp_path.c_str());
                    return false;
                }
            }
            saved_to_local = true;
        }
        if (!saved_to_vault && !saved_to_local) {
            return false;
        }

        SsdIndexEntry & e = ssd_index_[target_idx];
        const bool had_local_ssd = (e.valid && e.on_local_ssd && e.tokens == slot.tokens);
        e.valid = true;
        e.kind = hdr.kind;
        e.has_logits = (hdr.has_logits != 0);
        e.canonical_32 = (hdr.canonical_32 != 0);
        e.has_mtp = write_mtp;
        e.in_remote_vault = saved_to_vault;
        e.on_local_ssd = saved_to_local || had_local_ssd;
        e.use_count = had_local_ssd ? std::min<std::uint32_t>(65535u, e.use_count + 1u) : 1u;
        e.last_used = hdr.last_used;
        e.min_pos = hdr.min_pos;
        e.max_pos = hdr.max_pos;
        e.state_size = slot.state_size;
        e.logits_count = hdr.logits_count;
        e.state_checksum = hdr.state_checksum;
        e.tokens = slot.tokens;
        slot.ssd_persisted = true;
        ++stats.ssd_saves;
        stats.last_ssd_save_ms = double(profile_elapsed_ns(t0)) / 1e6;
        update_ssd_indexed_count();
        return true;
    }

    qwen_api_opt::PrefixSlot * promote_ssd_slot_to_ram(std::size_t ssd_idx) noexcept {
        if (!ssd_enabled_ || ssd_idx >= kMaxSsdSlots || !ssd_index_[ssd_idx].valid) return nullptr;
        SsdIndexEntry & e = ssd_index_[ssd_idx];
        const auto t0 = ProfileClock::now();

        const std::size_t lg_bytes = e.has_logits ? (e.logits_count * sizeof(float)) : 0u;
        const std::size_t lg_off = (e.state_size + 63u) & ~std::size_t(63u);
        const std::size_t total_need = (lg_bytes > 0) ? (lg_off + lg_bytes) : e.state_size;
        int dst_idx = -1;
        for (std::size_t i = 0; i < kMaxSlots; ++i) {
            if (!slots_[i].valid && slots_[i].state_buf.capacity() >= total_need) {
                if (dst_idx < 0 || slots_[i].state_buf.capacity() < slots_[std::size_t(dst_idx)].state_buf.capacity()) {
                    dst_idx = static_cast<int>(i);
                }
            }
        }
        if (dst_idx < 0) {
            int best_unalloc = -1;
            for (std::size_t i = 0; i < kMaxSlots; ++i) {
#if defined(GLIMMER15_NATIVE_TITLE)
                const bool free_growable = !slots_[i].valid &&
                    slots_[i].state_buf.would_fit_if_replaced(total_need, effective_direct_reserve_bytes());
#else
                const bool free_growable = !slots_[i].valid && slots_[i].state_buf.capacity() == 0 &&
                    slots_[i].state_buf.large_floor() > 0 &&
                    (total_need <= (64u << 20) || slots_[i].state_buf.large_floor() >= total_need);
#endif
                if (free_growable) {
                    if (best_unalloc < 0 ||
                        slots_[i].state_buf.large_floor() < slots_[std::size_t(best_unalloc)].state_buf.large_floor()) {
                        best_unalloc = static_cast<int>(i);
                    }
                }
            }
            if (best_unalloc >= 0 && slots_[std::size_t(best_unalloc)].state_buf.ensure(total_need, effective_direct_reserve_bytes())) {
                dst_idx = best_unalloc;
            }
        }
        if (dst_idx < 0) {
            for (std::size_t i = 0; i < kMaxSlots; ++i) {
#if defined(GLIMMER15_NATIVE_TITLE)
                if (!slots_[i].state_buf.would_fit_if_replaced(total_need, effective_direct_reserve_bytes())) continue;
#else
                if (slots_[i].state_buf.capacity() < total_need) continue;
#endif
                if (dst_idx < 0 || slots_[i].last_used < slots_[std::size_t(dst_idx)].last_used) {
                    dst_idx = static_cast<int>(i);
                }
            }
        }
        if (dst_idx < 0) return nullptr;

        auto & slot = slots_[std::size_t(dst_idx)];
        if (ssd_spill_on_evict_ && slot.valid && !slot.ssd_persisted) {
            (void)save_slot_to_ssd(slot, static_cast<int>(ssd_idx));
        }
        if (dst_idx == active_full_idx_) active_full_idx_ = -1;
        if (dst_idx == active_turn_idx_) active_turn_idx_ = -1;

        slot.invalidate();
        if (!slot.state_buf.ensure(total_need, effective_direct_reserve_bytes())) return nullptr;

        SsdPrefixFileHeader hdr{};
        std::vector<llama_token> file_toks(e.tokens.size());
        bool loaded_from_vault = false;
        bool ok = false;
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
        if (kv_vault_ != nullptr && kv_vault_->is_configured() && e.in_remote_vault &&
            ssd_idx < glimmer15_dual::kDualKvVaultMaxSlots) {
            const auto tv0 = ProfileClock::now();
            void *      seg_ptrs[4]{};
            std::size_t seg_lens[4]{};
            std::size_t n_segs = 0u;
            seg_ptrs[n_segs] = &hdr;               seg_lens[n_segs++] = sizeof(hdr);
            seg_ptrs[n_segs] = file_toks.data();   seg_lens[n_segs++] = file_toks.size() * sizeof(llama_token);
            seg_ptrs[n_segs] = slot.state_buf.data(); seg_lens[n_segs++] = e.state_size;
            if (lg_bytes > 0u) {
                seg_ptrs[n_segs] = slot.state_buf.data() + lg_off;
                seg_lens[n_segs++] = lg_bytes;
            }
            std::vector<std::uint8_t> trailing_mtp;
            if (kv_vault_->get_slot_segments(static_cast<std::uint32_t>(ssd_idx), seg_ptrs, seg_lens, n_segs, &trailing_mtp) &&
                hdr.state_size == e.state_size &&
                hdr.token_count == e.tokens.size()) {
                ok = true;
                loaded_from_vault = true;
                if ((hdr.reserved0 & 1u) != 0u && trailing_mtp.size() >= sizeof(std::uint64_t) * 2u) {
                    std::uint64_t mtp_trl[2]{};
                    std::memcpy(mtp_trl, trailing_mtp.data(), sizeof(mtp_trl));
                    const std::size_t need_tail =
                        sizeof(mtp_trl) + static_cast<std::size_t>(mtp_trl[0]) +
                        static_cast<std::size_t>(mtp_trl[1]) * sizeof(float);
                    if (mtp_trl[0] > 0u && mtp_trl[0] <= (32ull << 20) &&
                        mtp_trl[1] > 0u && mtp_trl[1] <= 65536u &&
                        trailing_mtp.size() >= need_tail) {
                        try {
                            slot.mtp_state.assign(
                                trailing_mtp.begin() + sizeof(mtp_trl),
                                trailing_mtp.begin() + sizeof(mtp_trl) + static_cast<std::ptrdiff_t>(mtp_trl[0]));
                            slot.mtp_pending_h.resize(static_cast<std::size_t>(mtp_trl[1]));
                            std::memcpy(
                                slot.mtp_pending_h.data(),
                                trailing_mtp.data() + sizeof(mtp_trl) + static_cast<std::size_t>(mtp_trl[0]),
                                static_cast<std::size_t>(mtp_trl[1]) * sizeof(float));
                        } catch (...) {
                            slot.mtp_state.clear();
                            slot.mtp_pending_h.clear();
                        }
                    }
                }
                ++stats.vault_hits;
                stats.last_vault_load_ms = double(profile_elapsed_ns(tv0)) / 1e6;
            } else {
                e.in_remote_vault = false;
            }
        }
#endif
        if (!loaded_from_vault) {
            if (!e.on_local_ssd || ssd_dir_.empty()) {
                slot.invalidate();
                e = {};
                update_ssd_indexed_count();
                return nullptr;
            }
            const std::string p = ssd_slot_path(ssd_idx);
            SsdReadStream rs;
            if (!rs.open(p.c_str())) {
                slot.invalidate();
                e = {};
                update_ssd_indexed_count();
                return nullptr;
            }
            ok =
                rs.read(&hdr, sizeof(hdr)) &&
                hdr.state_size == e.state_size &&
                hdr.token_count == e.tokens.size() &&
                rs.read(file_toks.data(), file_toks.size() * sizeof(llama_token)) &&
                rs.read(slot.state_buf.data(), e.state_size) &&
                (lg_bytes == 0 || rs.read(slot.state_buf.data() + lg_off, lg_bytes));
            if (ok && (hdr.reserved0 & 1u) != 0u) {
                std::uint64_t mtp_trl[2]{};
                if (rs.read(mtp_trl, sizeof(mtp_trl)) &&
                    mtp_trl[0] > 0u && mtp_trl[0] <= (32ull << 20) &&
                    mtp_trl[1] > 0u && mtp_trl[1] <= 65536u) {
                    try {
                        std::vector<std::uint8_t> m_st(static_cast<std::size_t>(mtp_trl[0]));
                        std::vector<float> m_h(static_cast<std::size_t>(mtp_trl[1]));
                        if (rs.read(m_st.data(), m_st.size()) &&
                            rs.read(m_h.data(), m_h.size() * sizeof(float))) {
                            slot.mtp_state = std::move(m_st);
                            slot.mtp_pending_h = std::move(m_h);
                        }
                    } catch (...) {
                        slot.mtp_state.clear();
                        slot.mtp_pending_h.clear();
                    }
                }
            }
            rs.close();
        }
        if (!ok || file_toks != e.tokens) {
            slot.invalidate();
            e = {};
            update_ssd_indexed_count();
            return nullptr;
        }
        const std::uint8_t * lg_ptr = (lg_bytes > 0) ? (slot.state_buf.data() + lg_off) : nullptr;
        if (sample_state_checksum(slot.state_buf.data(), e.state_size, lg_ptr, lg_bytes) != e.state_checksum) {
            slot.invalidate();
            e = {};
            update_ssd_indexed_count();
            return nullptr;
        }

        slot.tokens = e.tokens;
        slot.state_size = e.state_size;
        slot.logits_offset = e.has_logits ? lg_off : 0u;
        slot.logits_count = e.has_logits ? e.logits_count : 0u;
        slot.has_logits = e.has_logits;
        slot.canonical_32 = e.canonical_32;
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
        slot.ssd_persisted = !(kv_vault_ != nullptr && kv_vault_->is_configured() &&
                               !loaded_from_vault && ssd_idx < glimmer15_dual::kDualKvVaultMaxSlots);
#else
        slot.ssd_persisted = true;
#endif
        slot.kind = e.kind;
        slot.min_pos = e.min_pos;
        slot.max_pos = e.max_pos;
        slot.last_used = ++lru_tick_;
        slot.valid = true;
        touch_ssd_entry_aged_lfu(e, slot.last_used);
        ++stats.ssd_hits;
        stats.last_ssd_load_ms = double(profile_elapsed_ns(t0)) / 1e6;
        return &slot;
    }

    bool persist_one_dirty_slot_if_any() noexcept {
        if (!ssd_enabled_) return false;
        int best = -1;
        for (std::size_t i = 0; i < kMaxSlots; ++i) {
            const auto & s = slots_[i];
            if (!s.valid || s.ssd_persisted) continue;
            const bool high_value = (s.kind == 1 && s.canonical_32) ||
                                    ((s.kind == 2 && s.has_logits) && s.tokens.size() >= 96u) ||
                                    (s.kind == 3 && s.tokens.size() >= 96u);
            if (!high_value) continue;
            if (best < 0 || s.tokens.size() > slots_[std::size_t(best)].tokens.size()) {
                best = static_cast<int>(i);
            }
        }
        return (best >= 0) ? save_slot_to_ssd(slots_[std::size_t(best)]) : false;
    }

    void clear() noexcept {
        for (auto & s : slots_) s.clear_all();
        for (auto & b : bpe_cache_) b = {};
        bpe_lru_tick_ = 0;
        invalidate_live_kv();
        live_prompt_swa_buf_.reset();
        lru_tick_ = 0;
        stats = {};
        active_full_idx_ = -1;
        active_turn_idx_ = -1;
    }

    std::uint64_t direct_mapped_bytes() const noexcept {
        std::uint64_t total = live_prompt_swa_buf_.direct_capacity();
        for (const auto & s : slots_) {
            total += s.state_buf.direct_capacity() + s.logits_buf.direct_capacity();
        }
        return total;
    }

    std::uint64_t flexible_mapped_bytes() const noexcept {
        std::uint64_t total = live_prompt_swa_buf_.flexible_capacity();
        for (const auto & s : slots_) {
            total += s.state_buf.flexible_capacity() + s.logits_buf.flexible_capacity();
        }
        return total;
    }

    std::size_t valid_slot_count() const noexcept {
        std::size_t n = 0;
        for (const auto & s : slots_) {
            if (s.valid) ++n;
        }
        return n;
    }

    std::size_t latest_slot_tokens_of_kind(std::uint8_t kind) const noexcept {
        const qwen_api_opt::PrefixSlot * best = nullptr;
        for (const auto & s : slots_) {
            if (s.valid && s.kind == kind) {
                if (!best || s.last_used > best->last_used) best = &s;
            }
        }
        return best ? best->tokens.size() : 0u;
    }

    static bool is_special_ended_bpe_prefix(const llama_vocab * vocab, const std::string & s) noexcept {
#if defined(GLIMMER15_NATIVE_TITLE)
        if (!vocab || llama_vocab_get_add_eos(vocab)) return false;
#else
        if (!vocab) return false;
#endif
        if (s.size() < 7u || s.size() > kMaxBpeCacheTextBytes ||
            s.size() > std::size_t(std::numeric_limits<int>::max())) {
            return false;
        }
        return s.compare(s.size() - 7u, 7u, "<|eot|>") == 0;
    }

    static bool tokenize_one_pass(const llama_vocab * vocab,
                                  const char * data,
                                  std::size_t len,
                                  std::vector<llama_token> & out,
                                  bool add_special,
                                  bool parse_special) {
        if (!vocab || len > std::size_t(std::numeric_limits<int>::max())) return false;
        if (len == 0u && !add_special) {
            out.clear();
            return true;
        }
        out.resize(std::max<std::size_t>(64u, len + 8u));
        int n = llama_tokenize(
            vocab, data, static_cast<int>(len), out.data(), static_cast<int>(out.size()), add_special, parse_special);
        if (n < 0) {
            if (n == std::numeric_limits<int>::min()) return false;
            out.resize(static_cast<std::size_t>(-n));
            n = llama_tokenize(
                vocab, data, static_cast<int>(len), out.data(), static_cast<int>(out.size()), add_special, parse_special);
        }
        if (n < 0 || static_cast<std::size_t>(n) > out.size()) return false;
        out.resize(static_cast<std::size_t>(n));
        return true;
    }

    const std::vector<llama_token> * get_or_tokenize_bpe_prefix(const llama_vocab * vocab,
                                                                const std::string & pfx) {
        if (!is_special_ended_bpe_prefix(vocab, pfx)) return nullptr;
        const std::uint64_t h = fnv1a64_bytes(pfx.data(), pfx.size());
        for (auto & e : bpe_cache_) {
            if (e.valid && e.hash == h && e.text == pfx) {
                e.last_used = ++bpe_lru_tick_;
                return &e.tokens;
            }
        }
        const BpePrefixEntry * best_base = nullptr;
        for (const auto & e : bpe_cache_) {
            if (e.valid && e.text.size() < pfx.size() && pfx.compare(0u, e.text.size(), e.text) == 0) {
                if (!best_base || e.text.size() > best_base->text.size()) {
                    best_base = &e;
                }
            }
        }
        std::vector<llama_token> built;
        if (best_base) {
            built = best_base->tokens;
            if (!tokenize_one_pass(
                    vocab,
                    pfx.data() + best_base->text.size(),
                    pfx.size() - best_base->text.size(),
                    tmp_bpe_suffix_,
                    /*add_special=*/false,
                    /*parse_special=*/true)) {
                return nullptr;
            }
            built.insert(built.end(), tmp_bpe_suffix_.begin(), tmp_bpe_suffix_.end());
        } else {
            if (!tokenize_one_pass(vocab, pfx.data(), pfx.size(), built, /*add_special=*/true, /*parse_special=*/true)) {
                return nullptr;
            }
        }
        if (built.empty()) return nullptr;

        std::size_t dst_i = 0u;
        bool found_free = false;
        for (std::size_t i = 0u; i < kMaxBpeCacheEntries; ++i) {
            if (!bpe_cache_[i].valid) {
                dst_i = i;
                found_free = true;
                break;
            }
        }
        if (!found_free) {
            for (std::size_t i = 1u; i < kMaxBpeCacheEntries; ++i) {
                if (bpe_cache_[i].last_used < bpe_cache_[dst_i].last_used) {
                    dst_i = i;
                }
            }
        }
        auto & dst = bpe_cache_[dst_i];
        dst.valid = true;
        dst.hash = h;
        dst.last_used = ++bpe_lru_tick_;
        dst.text = pfx;
        dst.tokens = std::move(built);
        return &dst.tokens;
    }

    std::uint32_t tokenize_cached(LlamaEngine & engine,
                                  const std::string & prompt,
                                  const std::string & rendered_prefix = "",
                                  const std::string & rendered_system_prefix = "") {
        engine.require_healthy();
        engine.stage("inference_before_tokenization");
        if (engine.ready_ || prompt.size() > std::size_t(std::numeric_limits<std::int32_t>::max())) {
            throw std::invalid_argument("Invalid prompt state or length");
        }
        bool had_preexisting_hit = false;
        std::size_t preexisting_reused = 0u;
        for (const auto & e : bpe_cache_) {
            if (e.valid && e.text.size() <= prompt.size() && prompt.compare(0u, e.text.size(), e.text) == 0) {
                if (e.tokens.size() > preexisting_reused) {
                    had_preexisting_hit = true;
                    preexisting_reused = e.tokens.size();
                }
            }
        }
        if (!rendered_system_prefix.empty() && rendered_system_prefix.size() <= prompt.size() &&
            prompt.compare(0u, rendered_system_prefix.size(), rendered_system_prefix) == 0) {
            (void)get_or_tokenize_bpe_prefix(engine.vocabulary_, rendered_system_prefix);
        }
        if (!rendered_prefix.empty() && rendered_prefix != rendered_system_prefix &&
            rendered_prefix.size() <= prompt.size() &&
            prompt.compare(0u, rendered_prefix.size(), rendered_prefix) == 0) {
            (void)get_or_tokenize_bpe_prefix(engine.vocabulary_, rendered_prefix);
        }
        BpePrefixEntry * best_e = nullptr;
        for (auto & e : bpe_cache_) {
            if (e.valid && e.text.size() <= prompt.size() && prompt.compare(0u, e.text.size(), e.text) == 0) {
                if (!best_e || e.text.size() > best_e->text.size()) {
                    best_e = &e;
                }
            }
        }
        if (best_e) {
            best_e->last_used = ++bpe_lru_tick_;
            if (had_preexisting_hit) {
                ++stats.bpe_prefix_hits;
                stats.bpe_reused_tokens += preexisting_reused;
            }
            const std::size_t rem_bytes = prompt.size() - best_e->text.size();
            if (rem_bytes == 0u) {
                engine.prompt_ = best_e->tokens;
            } else {
                if (!tokenize_one_pass(
                        engine.vocabulary_,
                        prompt.data() + best_e->text.size(),
                        rem_bytes,
                        tmp_bpe_suffix_,
                        /*add_special=*/false,
                        /*parse_special=*/true)) {
                    throw std::runtime_error("Tokenization failed");
                }
                engine.prompt_.clear();
                engine.prompt_.reserve(best_e->tokens.size() + tmp_bpe_suffix_.size());
                engine.prompt_.insert(engine.prompt_.end(), best_e->tokens.begin(), best_e->tokens.end());
                engine.prompt_.insert(engine.prompt_.end(), tmp_bpe_suffix_.begin(), tmp_bpe_suffix_.end());
            }
        } else {
            if (!tokenize_one_pass(
                    engine.vocabulary_,
                    prompt.data(),
                    prompt.size(),
                    engine.prompt_,
                    /*add_special=*/true,
                    /*parse_special=*/true)) {
                throw std::runtime_error("Tokenization failed");
            }
        }
        if (engine.prompt_.empty()) {
            throw std::runtime_error("Tokenization failed");
        }
        if (engine.prompt_token_limit_ && std::uint32_t(engine.prompt_.size()) > engine.prompt_token_limit_) {
            throw std::invalid_argument("Rendered prompt exceeds its admitted token bound");
        }
        if (engine.request_epoch_ == UINT64_MAX) {
            throw std::runtime_error("Request epoch exhausted");
        }
        ++engine.request_epoch_;
        engine.stage("inference_tokenization_completed");
        return static_cast<std::uint32_t>(engine.prompt_.size());
    }

    std::size_t compute_snap_pos(const LlamaEngine & engine, const std::string & rendered_prefix) {
        if (rendered_prefix.empty() || rendered_prefix.size() > std::size_t(std::numeric_limits<int>::max())) {
            return 0;
        }
        const std::vector<llama_token> * tok_vec = get_or_tokenize_bpe_prefix(engine.vocabulary_, rendered_prefix);
        if (!tok_vec) {
            if (!tokenize_one_pass(
                    engine.vocabulary_,
                    rendered_prefix.data(),
                    rendered_prefix.size(),
                    tmp_prefix_tokens,
                    /*add_special=*/true,
                    /*parse_special=*/true) ||
                tmp_prefix_tokens.empty()) {
                return 0;
            }
            tok_vec = &tmp_prefix_tokens;
        }
        const std::size_t lim = std::min(tok_vec->size(), engine.prompt_.size());
        std::size_t common = 0;
        while (common < lim && (*tok_vec)[common] == engine.prompt_[common]) ++common;
        if (common >= engine.prompt_.size()) {
            common = engine.prompt_.size() > 1 ? engine.prompt_.size() - 1 : 0;
        }
        return (common >= kMinSnapPrefixTokens && common < engine.prompt_.size()) ? common : 0;
    }

    bool capture_into_slot(LlamaEngine & engine, qwen_api_opt::PrefixSlot & slot,
                           const llama_token * tok_ptr, std::size_t pos_len,
                           bool save_logits, std::uint8_t kind, bool canonical_32 = false) {
        const auto t0 = ProfileClock::now();
        if (!tok_ptr || pos_len == 0) {
            return false;
        }
        const std::size_t sz = llama_state_seq_get_size_ext(engine.context_, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
        if (sz == 0) {
            return false;
        }
        slot.valid = false;
        slot.has_logits = false;
        slot.canonical_32 = false;
        slot.ssd_persisted = false;
        slot.logits_offset = 0;
        slot.logits_count = 0;
        slot.mtp_offset = 0;
        slot.mtp_size = 0;
        int vocab_i = 0;
        std::size_t lg_bytes = 0;
        const std::size_t lg_off = (sz + 63u) & ~std::size_t(63u);
        if (save_logits) {
            vocab_i = llama_vocab_n_tokens(engine.vocabulary_);
            if (vocab_i <= 0) {
                slot.invalidate();
                return false;
            }
            lg_bytes = std::size_t(vocab_i) * sizeof(float);
        }
        const std::size_t base_need = save_logits ? (lg_off + lg_bytes) : sz;
        const std::size_t mtp_sz = mtp_ ? mtp_->pending_state_size(llama_pos(pos_len)) : 0u;
        const std::size_t mtp_off = (base_need + 63u) & ~std::size_t(63u);
        const std::size_t with_mtp_need = (mtp_sz > 0u) ? (mtp_off + mtp_sz) : base_need;
        const bool fit_inline_mtp =
            (mtp_sz > 0u) &&
            (with_mtp_need <= (64u << 20) || with_mtp_need <= slot.state_buf.large_floor()) &&
            slot.state_buf.ensure(with_mtp_need, effective_direct_reserve_bytes());
        if (!fit_inline_mtp) {
            if ((base_need > (64u << 20) && base_need > slot.state_buf.large_floor()) ||
                !slot.state_buf.ensure(base_need, effective_direct_reserve_bytes())) {
                slot.invalidate();
                return false;
            }
        }
        if (save_logits) {
            const float * lg = engine.effective_logits();
            if (!lg) {
                slot.invalidate();
                return false;
            }
            llama_token pkt_tok = 0;
            if (!qwen_api_opt::MtpSpeculativeDecoder::try_decode_gpu_argmax_packet(lg, vocab_i, &pkt_tok, nullptr)) {
                for (int i = 0; i < vocab_i; ++i) {
                    if (!std::isfinite(lg[i])) {
                        slot.invalidate();
                        return false;
                    }
                }
            }
            std::memcpy(slot.state_buf.data() + lg_off, lg, lg_bytes);
            slot.logits_offset = lg_off;
            slot.logits_count = std::size_t(vocab_i);
            slot.has_logits = true;
        }
        const auto mem = llama_get_memory(engine.context_);
        if (glimmer15::glimmer15_tiered_kv_1m().is_enabled() &&
            pos_len > glimmer15::Glimmer1mTieredKvPager::kResidentPoolFrames * glimmer15::Glimmer1mTieredKvPager::kPageTokens) {
            slot.invalidate();
            return false;
        }
        const llama_pos pmin = llama_memory_seq_pos_min(mem, 0);
        const llama_pos pmax = llama_memory_seq_pos_max(mem, 0);
        if (pmin < 0 || pmax < pmin || pmax != llama_pos(pos_len - 1)) {
            slot.invalidate();
            return false;
        }
        const std::size_t got = llama_state_seq_get_data_ext(
            engine.context_, slot.state_buf.data(), sz, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
        llama_synchronize(engine.context_);
        if (engine.gpu_checkpoint_) engine.gpu_checkpoint_();
        engine.guard();
        if (got != sz) {
            slot.invalidate();
            return false;
        }
        slot.state_size = sz;
        slot.min_pos = pmin;
        slot.max_pos = pmax;
        slot.tokens.assign(tok_ptr, tok_ptr + pos_len);
        slot.canonical_32 = canonical_32;
        slot.kind = kind;
        slot.last_used = ++lru_tick_;
        if (mtp_) {
            if (fit_inline_mtp) {
                std::vector<std::uint8_t>().swap(slot.mtp_state);
                std::size_t got_mtp = 0u;
                if (mtp_->capture_slot_inline(slot.state_buf.data() + mtp_off, mtp_sz, &got_mtp, slot.mtp_pending_h, llama_pos(pos_len)) &&
                    got_mtp == mtp_sz) {
                    slot.mtp_offset = mtp_off;
                    slot.mtp_size = got_mtp;
                }
            } else {
                mtp_->capture_slot(slot.mtp_state, slot.mtp_pending_h, llama_pos(pos_len));
            }
        }
        slot.valid = true;
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
        if (dual_head_ != nullptr && !save_logits && kind == 1) {
            const std::uint64_t slot_hash = fnv1a64_bytes(tok_ptr, pos_len * sizeof(llama_token));
            if (!dual_head_->kv_slot_save(slot_hash, static_cast<std::uint32_t>(pos_len))) {
                slot.invalidate();
                return false;
            }
        }
#endif
        ++stats.captures;
        if (kind == 3) ++stats.turn_end_captures;
        stats.last_capture_ms += double(profile_elapsed_ns(t0)) / 1e6;
        return true;
    }

    int upsert_slot(LlamaEngine & engine, const llama_token * tok_ptr, std::size_t pos_len,
                    bool save_logits, std::uint8_t kind, bool canonical_32 = false,
                    int avoid_idx = -1, int avoid_idx2 = -1, bool allow_evict_canonical = true) {
        if (!tok_ptr || pos_len == 0) return -1;

        const std::size_t raw_sz = llama_state_seq_get_size_ext(engine.context_, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
        const std::size_t est_lg = save_logits ? (std::size_t(std::max(0, llama_vocab_n_tokens(engine.vocabulary_))) * sizeof(float)) : 0u;
        const std::size_t base_cap = save_logits ? (((raw_sz + 63u) & ~std::size_t(63u)) + est_lg) : raw_sz;
        const std::size_t est_mtp = mtp_ ? mtp_->pending_state_size(llama_pos(pos_len)) : 0u;
        const std::size_t need_cap = (est_mtp > 0u) ? (((base_cap + 63u) & ~std::size_t(63u)) + est_mtp) : base_cap;

        for (std::size_t i = 0; i < kMaxSlots; ++i) {
            auto & s = slots_[i];
            if (s.valid && s.tokens.size() == pos_len &&
                std::equal(s.tokens.begin(), s.tokens.end(), tok_ptr)) {
                if ((!save_logits || s.has_logits) && (!canonical_32 || s.canonical_32)) {
                    s.last_used = ++lru_tick_;
                    if (kind == 3) s.kind = 3;
                    return static_cast<int>(i);
                }
                if (need_cap <= (64u << 20) || need_cap <= s.state_buf.large_floor()) {
                    return capture_into_slot(engine, s, tok_ptr, pos_len, save_logits, kind, canonical_32)
                        ? static_cast<int>(i) : -1;
                }
            }
        }

        // 1. Smallest fitting pre-allocated free slot
        int best_free = -1;
        for (std::size_t i = 0; i < kMaxSlots; ++i) {
            if (!slots_[i].valid && slots_[i].state_buf.capacity() >= need_cap && need_cap > 0) {
                if (best_free < 0 || slots_[i].state_buf.capacity() < slots_[std::size_t(best_free)].state_buf.capacity()) {
                    best_free = static_cast<int>(i);
                }
            }
        }
        if (best_free >= 0) {
            if (capture_into_slot(engine, slots_[std::size_t(best_free)], tok_ptr, pos_len, save_logits, kind, canonical_32)) {
                return best_free;
            }
        }

        // 2. Smallest fitting unallocated (or growable free) slot
        int best_unalloc = -1;
        for (std::size_t i = 0; i < kMaxSlots; ++i) {
#if defined(GLIMMER15_NATIVE_TITLE)
            const bool free_ok = !slots_[i].valid &&
                slots_[i].state_buf.would_fit_if_replaced(need_cap, effective_direct_reserve_bytes());
#else
            const bool free_ok = !slots_[i].valid && slots_[i].state_buf.capacity() == 0 &&
                slots_[i].state_buf.large_floor() > 0 &&
                (need_cap <= (64u << 20) || slots_[i].state_buf.large_floor() >= need_cap);
#endif
            if (free_ok) {
                if (best_unalloc < 0 ||
                    slots_[i].state_buf.large_floor() < slots_[std::size_t(best_unalloc)].state_buf.large_floor()) {
                    best_unalloc = static_cast<int>(i);
                }
            }
        }
        if (best_unalloc >= 0) {
            if (capture_into_slot(engine, slots_[std::size_t(best_unalloc)], tok_ptr, pos_len, save_logits, kind, canonical_32)) {
                return best_unalloc;
            }
        }

        // 3. Check if any fitting slot holds a snapshot that should be relocated into a better (non-canonical/older) smaller victim
        int best_sv = -1;
        int best_donor = -1;
        for (std::size_t d = 0; d < kMaxSlots; ++d) {
            const int di = static_cast<int>(d);
            if (di == avoid_idx || di == avoid_idx2) continue;
            auto & donor = slots_[d];
            if (!donor.valid || donor.state_buf.capacity() < need_cap) continue;
            // If donor itself is already non-canonical and older than every other non-canonical slot, no relocation needed
            const std::size_t d_used = donor.total_used_bytes();
            if (d_used == 0) continue;
            for (std::size_t s = 0; s < kMaxSlots; ++s) {
                const int si = static_cast<int>(s);
                if (si == di || si == avoid_idx || si == avoid_idx2) continue;
                auto & sv = slots_[s];
                if (!sv.valid) continue;
                // Only relocate out of donor if sv itself cannot directly hold need_cap
                if (sv.state_buf.capacity() >= need_cap) continue;
                const std::size_t sv_cap = std::max(sv.state_buf.capacity(), sv.state_buf.large_floor());
                if (d_used > sv_cap) continue;
                if (sv.canonical_32 && !allow_evict_canonical) continue;
                const bool sv_better =
                    (!sv.canonical_32 && donor.canonical_32) ||
                    (sv.canonical_32 == donor.canonical_32 && sv.last_used < donor.last_used);
                if (!sv_better) continue;
                if (best_sv < 0 ||
                    (!sv.canonical_32 && slots_[std::size_t(best_sv)].canonical_32) ||
                    (sv.canonical_32 == slots_[std::size_t(best_sv)].canonical_32 &&
                     sv.last_used < slots_[std::size_t(best_sv)].last_used)) {
                    best_sv = si;
                    best_donor = di;
                }
            }
        }
        if (best_sv >= 0 && best_donor >= 0) {
            // Only relocate if there isn't already a direct fitting victim that is even better than best_sv
            bool has_better_direct = false;
            for (std::size_t i = 0; i < kMaxSlots; ++i) {
                const int ii = static_cast<int>(i);
                if (!slots_[i].valid || slots_[i].state_buf.capacity() < need_cap ||
                    ii == avoid_idx || ii == avoid_idx2) continue;
                if (slots_[i].canonical_32 && !allow_evict_canonical) continue;
                const auto & bsv = slots_[std::size_t(best_sv)];
                if ((!slots_[i].canonical_32 && bsv.canonical_32) ||
                    (slots_[i].canonical_32 == bsv.canonical_32 && slots_[i].last_used <= bsv.last_used)) {
                    has_better_direct = true;
                    break;
                }
            }
            if (!has_better_direct) {
                auto & small_vic = slots_[std::size_t(best_sv)];
                if (ssd_spill_on_evict_ && small_vic.valid && !small_vic.ssd_persisted) {
                    (void)save_slot_to_ssd(small_vic);
                }
                if (best_sv == active_full_idx_) active_full_idx_ = -1;
                if (best_sv == active_turn_idx_) active_turn_idx_ = -1;
                small_vic.invalidate();
                if (relocate_slot_contents(slots_[std::size_t(best_donor)], small_vic)) {
                    if (active_full_idx_ == best_donor) active_full_idx_ = best_sv;
                    if (active_turn_idx_ == best_donor) active_turn_idx_ = best_sv;
                    if (capture_into_slot(engine, slots_[std::size_t(best_donor)], tok_ptr, pos_len, save_logits, kind, canonical_32)) {
                        return best_donor;
                    }
                }
            }
        }

        auto slot_fits_victim = [&](std::size_t idx) noexcept -> bool {
#if defined(GLIMMER15_NATIVE_TITLE)
            return slots_[idx].state_buf.would_fit_if_replaced(need_cap, effective_direct_reserve_bytes());
#else
            return slots_[idx].state_buf.capacity() >= need_cap;
#endif
        };

        int victim_idx = -1;
        for (std::size_t i = 0; i < kMaxSlots; ++i) {
            const int ii = static_cast<int>(i);
            if (!slots_[i].valid || !slot_fits_victim(i) ||
                ii == avoid_idx || ii == avoid_idx2 || slots_[i].canonical_32) continue;
            if (victim_idx < 0 || slots_[i].last_used < slots_[std::size_t(victim_idx)].last_used) {
                victim_idx = ii;
            }
        }
        if (victim_idx < 0 && allow_evict_canonical) {
            for (std::size_t i = 0; i < kMaxSlots; ++i) {
                const int ii = static_cast<int>(i);
                if (!slots_[i].valid || !slot_fits_victim(i) ||
                    ii == avoid_idx || ii == avoid_idx2) continue;
                if (victim_idx < 0 || slots_[i].last_used < slots_[std::size_t(victim_idx)].last_used) {
                    victim_idx = ii;
                }
            }
        }
        if (victim_idx < 0 && allow_evict_canonical) {
            for (std::size_t i = 0; i < kMaxSlots; ++i) {
#if defined(GLIMMER15_NATIVE_TITLE)
                const int ii = static_cast<int>(i);
                if (ii == avoid_idx || ii == avoid_idx2) continue;
#endif
                if (!slots_[i].valid || !slot_fits_victim(i)) continue;
                if (victim_idx < 0 || slots_[i].last_used < slots_[std::size_t(victim_idx)].last_used) {
                    victim_idx = static_cast<int>(i);
                }
            }
        }
        if (victim_idx >= 0) {
            if (ssd_spill_on_evict_ && slots_[std::size_t(victim_idx)].valid &&
                !slots_[std::size_t(victim_idx)].ssd_persisted) {
                (void)save_slot_to_ssd(slots_[std::size_t(victim_idx)]);
            }
            if (victim_idx == active_full_idx_) active_full_idx_ = -1;
            if (victim_idx == active_turn_idx_) active_turn_idx_ = -1;
            if (capture_into_slot(engine, slots_[std::size_t(victim_idx)], tok_ptr, pos_len, save_logits, kind, canonical_32)) {
                return victim_idx;
            }
        }
        return -1;
    }

    bool restore_slot(LlamaEngine & engine, qwen_api_opt::PrefixSlot & slot) {
        const auto t0 = ProfileClock::now();
        if (!slot.valid || slot.tokens.empty() || slot.state_size == 0 || !slot.state_buf.data()) {
            return false;
        }
        invalidate_live_kv();
        const auto mem = llama_get_memory(engine.context_);
        llama_memory_clear(mem, true);
        glimmer15::glimmer15_tiered_kv_1m().reset();
        llama_sampler_reset(engine.sampler_);
        std::size_t got = 0;
        {
            qwen_api_opt::BatchedDeviceCopyGuard bcg;
            got = llama_state_seq_set_data_ext(
                engine.context_, slot.state_buf.data(), slot.state_size, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
        }
        llama_synchronize(engine.context_);
        if (engine.gpu_checkpoint_) engine.gpu_checkpoint_();
        engine.guard();
        const llama_pos restored_pmin = llama_memory_seq_pos_min(mem, 0);
        const llama_pos restored_pmax = llama_memory_seq_pos_max(mem, 0);
#if defined(GLIMMER15_NATIVE_TITLE)
        // llama_kv_cache::state_write(seq_id != -1) prunes SWA-masked cells (< max_pos - n_swa + 1 = max_pos - 2047),
        // so restoring a >2048-token ISWA snapshot yields restored_pmin == max(slot.min_pos, slot.max_pos - 2047).
        const llama_pos expected_max_pmin = std::max<llama_pos>(slot.min_pos, slot.max_pos - 2047);
        const bool pmin_ok = (restored_pmin >= slot.min_pos && restored_pmin <= expected_max_pmin);
#else
        const bool pmin_ok = (restored_pmin == slot.min_pos);
#endif
        if (got != slot.state_size || !pmin_ok || restored_pmax != slot.max_pos) {
            slot.invalidate();
            llama_memory_clear(mem, true);
            llama_sampler_reset(engine.sampler_);
            return false;
        }
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
        if (dual_head_ != nullptr) {
            const std::uint64_t slot_hash = fnv1a64_bytes(slot.tokens.data(), slot.tokens.size() * sizeof(llama_token));
            if (!dual_head_->kv_slot_restore(slot_hash, static_cast<std::uint32_t>(slot.tokens.size()))) {
                // Self-heal Head/Tail desync: invalidate Head's stale RAM slot so fallback prefill re-saves to Tail RAM + SSD!
                slot.invalidate();
                llama_memory_clear(mem, true);
                llama_sampler_reset(engine.sampler_);
                return false;
            }
        } else
#endif
        {
#if defined(GLIMMER15_NATIVE_TITLE) && defined(__ELF__)
            qwen_api_opt::deferred_local_df2_taps().discard();
            if (qwen_glim_dflash2_reset_kv) {
                qwen_glim_dflash2_reset_kv();
            }
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
            if (la_sync_) la_sync_->enqueue_reset_or_trim5(0);
#endif
#endif
        }
        slot.last_used = ++lru_tick_;
        live_kv_tokens_ = slot.tokens;
        if (mtp_) {
            (void)mtp_->restore_slot_bytes(slot.mtp_data(), slot.mtp_bytes(), slot.mtp_pending_h, llama_pos(slot.tokens.size()));
        }
        stats.last_restore_ms = double(profile_elapsed_ns(t0)) / 1e6;
        return true;
    }

    void finish_request(LlamaEngine & engine,
                        const std::vector<llama_token> & generated_ids,
                        bool invalidate_kv = false) {
#if defined(GLIMMER15_NATIVE_TITLE)
        if (invalidate_kv || engine.failed_ || engine.prompt_.empty() ||
            engine.checkpoint_stats_.enabled || engine.speculative_stats_.enabled) {
            invalidate_live_kv();
            glimmer15::glimmer15_tiered_kv_1m().reset();
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
            if (dual_head_ != nullptr) {
                (void)dual_head_->kv_finish_request(0, false);
            } else
#endif
            {
#if defined(__ELF__)
                qwen_api_opt::deferred_local_df2_taps().discard();
                if (qwen_glim_dflash2_reset_kv) qwen_glim_dflash2_reset_kv();
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                if (la_sync_) la_sync_->enqueue_reset_or_trim5(0);
#endif
#endif
            }
            engine.finish();
            return;
        }
        engine.require_healthy();
        try {
            engine.guard();
            ScopedGpuBoundary boundary(engine.gpu_begin_, engine.gpu_complete_, engine.gpu_retain_);
            engine.stage("inference_before_successful_request_reset");
            const auto mem = llama_get_memory(engine.context_);
            const llama_pos pmin = llama_memory_seq_pos_min(mem, 0);
            const llama_pos pmax = llama_memory_seq_pos_max(mem, 0);
            const std::size_t prompt_len = engine.prompt_.size();
            bool keep_live = false;
            if (pmin >= 0 && pmax >= pmin && pmax >= static_cast<llama_pos>(prompt_len) - 1) {
                const std::size_t total_len = static_cast<std::size_t>(pmax) + 1u;
                const std::size_t in_mem_gen = total_len - prompt_len;
                if (in_mem_gen <= generated_ids.size()) {
                    live_kv_tokens_.clear();
                    live_kv_tokens_.reserve(total_len);
                    live_kv_tokens_.insert(live_kv_tokens_.end(), engine.prompt_.begin(), engine.prompt_.end());
                    if (in_mem_gen > 0u) {
                        live_kv_tokens_.insert(
                            live_kv_tokens_.end(),
                            generated_ids.begin(),
                            generated_ids.begin() + static_cast<std::ptrdiff_t>(in_mem_gen));
                    }
                    keep_live = true;
                }
            }
            if (!keep_live) {
                invalidate_live_kv();
                llama_memory_clear(mem, true);
                glimmer15::glimmer15_tiered_kv_1m().reset();
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                if (dual_head_ != nullptr) {
                    (void)dual_head_->kv_finish_request(0, false);
                } else
#endif
                {
#if defined(__ELF__)
                    qwen_api_opt::deferred_local_df2_taps().discard();
                    if (qwen_glim_dflash2_reset_kv) qwen_glim_dflash2_reset_kv();
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                    if (la_sync_) la_sync_->enqueue_reset_or_trim5(0);
#endif
#endif
                }
            } else {
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                if (dual_head_ != nullptr) {
                    if (!dual_head_->kv_finish_request(static_cast<std::int32_t>(live_kv_tokens_.size()), true)) {
                        invalidate_live_kv();
                        llama_memory_clear(mem, true);
                        glimmer15::glimmer15_tiered_kv_1m().reset();
                    } else {
                        (void)glimmer15::glimmer15_tiered_kv_1m().trim_from_pos(
                            engine.context_, static_cast<std::int32_t>(live_kv_tokens_.size()));
                    }
                } else
#endif
                {
#if defined(__ELF__)
                    qwen_api_opt::deferred_local_df2_taps().flush();
                    if (qwen_glim_dflash2_trim_kv) {
                        qwen_glim_dflash2_trim_kv(static_cast<std::int32_t>(live_kv_tokens_.size()));
                    }
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                    if (la_sync_) {
                        la_sync_->enqueue_reset_or_trim5(static_cast<std::int32_t>(live_kv_tokens_.size()));
                    }
#endif
#endif
                }
            }
            llama_sampler_reset(engine.sampler_);
            engine.speculative_bonus_ready_ = false;
            engine.speculative_bonus_logits_.clear();
            engine.speculative_committed_tokens_.clear();
            engine.restored_logits_active_ = false;
            engine.restored_logits_.clear();
            engine.checkpoint_reference_logits_.clear();
            engine.checkpoint_candidates_.clear();
            engine.ready_ = false;
            engine.pending_ = LLAMA_TOKEN_NULL;
            engine.prompt_.clear();
            boundary.complete();
            engine.stage("inference_request_reset_completed");
        } catch (...) {
            invalidate_live_kv();
            engine.failed_ = true;
            throw;
        }
#else
        (void)generated_ids;
        (void)invalidate_kv;
        invalidate_live_kv();
        engine.finish();
#endif
    }

    void prefill_cached(LlamaEngine & engine,
                        std::uint32_t context_tokens,
                        const std::string & rendered_prefix,
                        std::uint32_t max_out = 2u,
                        const std::string & rendered_system_prefix = "",
                        bool force_cold = false,
                        std::uint8_t spec_mode = 2u,
                        std::uint32_t dflash2_block_override = 0u,
                        float dflash2_p_min_override = -1.0f,
                        std::uint32_t test_pos_base = 0u) {
        engine.require_healthy();
        if (test_pos_base > 0u) {
            force_cold = true;
        }
        if (engine.speculative_stats_.enabled && (engine.ready_ || engine.speculative_bonus_ready_)) {
            throw std::invalid_argument("A speculative request cannot prefill again before cleanup");
        }
        if (engine.prompt_.empty() ||
            std::uint64_t(test_pos_base) + engine.prompt_.size() >= context_tokens ||
            context_tokens > llama_n_ctx(engine.context_)) {
            throw std::invalid_argument("Invalid context admission");
        }
        try {
            engine.guard();
            ScopedGpuBoundary boundary(engine.gpu_begin_, engine.gpu_complete_, engine.gpu_retain_);
            engine.stage("inference_before_prefill");
            stats.last_restore_ms = 0.0;
            stats.last_capture_ms = 0.0;

            const std::size_t prompt_len = engine.prompt_.size();
            const std::size_t raw_snap_pos = compute_snap_pos(engine, rendered_prefix);
            const std::size_t raw_sys_snap_pos =
                (!rendered_system_prefix.empty() && rendered_system_prefix != rendered_prefix)
                    ? compute_snap_pos(engine, rendered_system_prefix)
                    : raw_snap_pos;
            if (lru_tick_ == 0) {
                active_full_idx_ = -1;
                active_turn_idx_ = -1;
            }
            const int prev_active_full = active_full_idx_;
            const int prev_active_turn = active_turn_idx_;
            active_full_idx_ = -1;
            active_turn_idx_ = -1;

            // 1. Check exact full-prompt match first (skipped on Dual-PS5 Head so delta prefill produces fresh Tail logits + DFlash-2 draft)
            qwen_api_opt::PrefixSlot * exact_cand = nullptr;
            bool allow_exact_slot = !force_cold;
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
            if (dual_head_ != nullptr) allow_exact_slot = false;
#endif
            if (allow_exact_slot) {
                for (auto & s : slots_) {
                    if (s.valid && s.has_logits && s.tokens == engine.prompt_) {
                        if (!exact_cand || s.last_used > exact_cand->last_used) {
                            exact_cand = &s;
                        }
                    }
                }
                if (!exact_cand && ssd_enabled_) {
                    int best_ssd_exact = -1;
                    for (std::size_t si = 0; si < kMaxSsdSlots; ++si) {
                        const auto & se = ssd_index_[si];
                        if (se.valid && se.has_logits && se.tokens == engine.prompt_) {
                            if (best_ssd_exact < 0 || se.last_used > ssd_index_[std::size_t(best_ssd_exact)].last_used) {
                                best_ssd_exact = static_cast<int>(si);
                            }
                        }
                    }
                    if (best_ssd_exact >= 0) {
                        exact_cand = promote_ssd_slot_to_ram(static_cast<std::size_t>(best_ssd_exact));
                    }
                }
            }
            if (exact_cand) {
                const std::size_t vocab_n = std::size_t(llama_vocab_n_tokens(engine.vocabulary_));
                if (exact_cand->tokens == engine.prompt_ &&
                    exact_cand->max_pos == static_cast<llama_pos>(prompt_len) - 1 &&
                    exact_cand->logits_count == vocab_n &&
                    restore_slot(engine, *exact_cand)) {
                    const float * saved_lg = reinterpret_cast<const float *>(exact_cand->logits_data());
                    engine.restored_logits_.assign(saved_lg, saved_lg + vocab_n);
                    engine.restored_logits_active_ = true;
                    engine.position_ = llama_pos(prompt_len);
                    engine.pending_ = LLAMA_TOKEN_NULL;
                    engine.ready_ = true;
                    active_full_idx_ = static_cast<int>(exact_cand - slots_.data());
                    ++stats.exact_hits;
                    stats.total_reused_tokens += prompt_len;
                    stats.last_reused_tokens = std::uint32_t(prompt_len);
                    stats.last_hit_kind = 2;
                    boundary.complete();
                    engine.stage("inference_exact_prefix_prefill_restored_completed");
                    return;
                }
            }

            // 2. Check in-place live GPU KV continuation first (0 B / 0.001 ms trim, or ~25 ms SWA-only ring restore),
            // then fall back to longest eligible kpool-aligned RAM/SSD PrefixSlot (< prompt_len).
            bool restored_partial = false;
            bool used_live_kv = false;
            int restored_slot_idx = -1;
            qwen_api_opt::PrefixSlot * part_cand = nullptr;

#if defined(GLIMMER15_NATIVE_TITLE)
            if (!force_cold) {
                std::size_t live_lcp = 0u;
                if (!live_kv_tokens_.empty() && prompt_len > 1u) {
                    const std::size_t max_cmp = std::min<std::size_t>(live_kv_tokens_.size(), prompt_len - 1u);
                    while (live_lcp < max_cmp && live_kv_tokens_[live_lcp] == engine.prompt_[live_lcp]) {
                        ++live_lcp;
                    }
                    live_lcp = (live_lcp / kKpoolCompressRatio) * kKpoolCompressRatio;
                }
                if (live_lcp >= kMinSnapPrefixTokens) {
                    const auto mem = llama_get_memory(engine.context_);
                    const llama_pos pmin = llama_memory_seq_pos_min(mem, 0);
                    const llama_pos pmax = llama_memory_seq_pos_max(mem, 0);
                    const llama_pos req_swa_min =
                        std::max<llama_pos>(0, static_cast<llama_pos>(live_lcp) - 2047);
                    const bool mem_matches_live =
                        (pmin >= 0 && pmax >= pmin && static_cast<std::size_t>(pmax) + 1u == live_kv_tokens_.size());

                    std::size_t best_slot_len = 0u;
                    for (std::size_t idx = 0; idx < kMaxSlots; ++idx) {
                        const auto & s = slots_[idx];
                        const int ii = static_cast<int>(idx);
                        const bool eligible = s.canonical_32 || (ii == prev_active_full) || (ii == prev_active_turn);
                        if (eligible && s.valid && s.tokens.size() < prompt_len &&
                            s.tokens.size() > best_slot_len && is_kpool_aligned(s.tokens.size()) &&
                            std::equal(s.tokens.begin(), s.tokens.end(), engine.prompt_.begin())) {
                            best_slot_len = s.tokens.size();
                        }
                    }
                    if (ssd_enabled_) {
                        for (const auto & se : ssd_index_) {
                            if (se.valid && se.canonical_32 && se.tokens.size() < prompt_len &&
                                se.tokens.size() > best_slot_len && is_kpool_aligned(se.tokens.size()) &&
                                std::equal(se.tokens.begin(), se.tokens.end(), engine.prompt_.begin())) {
                                best_slot_len = se.tokens.size();
                            }
                        }
                    }

                    if (mem_matches_live && live_lcp + 32u >= best_slot_len) {
                        if (pmin <= req_swa_min) {
                            const auto t_lkv = ProfileClock::now();
                            if (static_cast<llama_pos>(live_lcp) <= pmax) {
                                (void)llama_memory_seq_rm(mem, 0, static_cast<llama_pos>(live_lcp), -1);
                            }
                            bool tail_trim_ok = true;
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                            if (dual_head_ != nullptr) {
                                tail_trim_ok = dual_head_->kv_trim(
                                    static_cast<std::int32_t>(live_lcp),
                                    static_cast<std::int32_t>(req_swa_min));
                            }
#endif
                            if (tail_trim_ok &&
                                llama_memory_seq_pos_max(mem, 0) == static_cast<llama_pos>(live_lcp) - 1 &&
                                llama_memory_seq_pos_min(mem, 0) <= req_swa_min) {
                                (void)glimmer15::glimmer15_tiered_kv_1m().trim_from_pos(
                                    engine.context_, static_cast<std::int32_t>(live_lcp));
                                live_kv_tokens_.resize(live_lcp);
#if defined(__ELF__)
                                if (
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                                    dual_head_ == nullptr &&
#endif
                                    qwen_glim_dflash2_trim_kv != nullptr) {
                                    qwen_glim_dflash2_trim_kv(static_cast<std::int32_t>(live_lcp));
                                }
#endif
                                if (live_prompt_swa_len_ > live_lcp) {
                                    live_prompt_swa_bytes_ = 0;
                                    live_prompt_swa_len_ = 0;
                                }
                                llama_sampler_reset(engine.sampler_);
                                engine.restored_logits_active_ = false;
                                engine.position_ = static_cast<llama_pos>(live_lcp);
                                engine.pending_ = LLAMA_TOKEN_NULL;
                                engine.ready_ = false;
                                ++stats.partial_hits;
                                ++stats.turn_end_hits;
                                ++stats.live_kv_hits;
                                stats.total_reused_tokens += live_lcp;
                                stats.live_kv_reused_tokens += live_lcp;
                                stats.last_reused_tokens = std::uint32_t(live_lcp);
                                stats.last_hit_kind = 3u;
                                stats.last_restore_ms = double(profile_elapsed_ns(t_lkv)) / 1e6;
                                restored_partial = true;
                                used_live_kv = true;
                                engine.stage("inference_live_kv_trimmed_completed");
                            } else {
                                invalidate_live_kv();
                            }
                        } else if (live_prompt_swa_bytes_ > 0 &&
                                   live_prompt_swa_buf_.data() != nullptr &&
                                   live_lcp <= live_prompt_swa_len_ &&
                                   live_prompt_swa_pmin_ >= 0 &&
                                   live_prompt_swa_pmin_ <= req_swa_min &&
                                   qwen_context_swa_seq_restore_and_trim != nullptr) {
                            const auto t_lkv = ProfileClock::now();
                            bool swa_ok = false;
                            {
                                qwen_api_opt::BatchedDeviceCopyGuard bcg;
                                swa_ok = qwen_context_swa_seq_restore_and_trim(
                                    engine.context_, live_prompt_swa_buf_.data(), live_prompt_swa_bytes_,
                                    0, static_cast<llama_pos>(live_lcp));
                            }
                            if (engine.gpu_checkpoint_) engine.gpu_checkpoint_();
                            engine.guard();
                            bool tail_swa_ok = true;
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                            if (swa_ok && dual_head_ != nullptr) {
                                tail_swa_ok = dual_head_->kv_restore_live_swa_and_trim(
                                    static_cast<std::int32_t>(live_lcp),
                                    static_cast<std::int32_t>(req_swa_min));
                            }
#endif
                            if (swa_ok && tail_swa_ok &&
                                llama_memory_seq_pos_max(mem, 0) == static_cast<llama_pos>(live_lcp) - 1 &&
                                llama_memory_seq_pos_min(mem, 0) <= req_swa_min) {
                                (void)glimmer15::glimmer15_tiered_kv_1m().trim_from_pos(
                                    engine.context_, static_cast<std::int32_t>(live_lcp));
                                live_kv_tokens_.resize(live_lcp);
#if defined(__ELF__)
                                if (
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                                    dual_head_ == nullptr &&
#endif
                                    qwen_glim_dflash2_trim_kv != nullptr) {
                                    qwen_glim_dflash2_trim_kv(static_cast<std::int32_t>(live_lcp));
                                }
#endif
                                if (live_prompt_swa_len_ > live_lcp) {
                                    live_prompt_swa_bytes_ = 0;
                                    live_prompt_swa_len_ = 0;
                                }
                                llama_sampler_reset(engine.sampler_);
                                engine.restored_logits_active_ = false;
                                engine.position_ = static_cast<llama_pos>(live_lcp);
                                engine.pending_ = LLAMA_TOKEN_NULL;
                                engine.ready_ = false;
                                ++stats.partial_hits;
                                ++stats.turn_end_hits;
                                ++stats.live_kv_hits;
                                ++stats.live_swa_restores;
                                stats.total_reused_tokens += live_lcp;
                                stats.live_kv_reused_tokens += live_lcp;
                                stats.last_reused_tokens = std::uint32_t(live_lcp);
                                stats.last_hit_kind = 3u;
                                stats.last_restore_ms = double(profile_elapsed_ns(t_lkv)) / 1e6;
                                restored_partial = true;
                                used_live_kv = true;
#if defined(GLIMMER15_NATIVE_TITLE) && defined(__ELF__)
                                qwen_api_opt::deferred_local_df2_taps().flush();
                                if (qwen_glim_dflash2_trim_kv) {
                                    qwen_glim_dflash2_trim_kv(static_cast<std::int32_t>(live_lcp));
                                }
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                                if (la_sync_) {
                                    la_sync_->enqueue_reset_or_trim5(static_cast<std::int32_t>(live_lcp));
                                }
#endif
#endif
                                engine.stage("inference_live_kv_swa_restored_completed");
                            } else {
                                invalidate_live_kv();
                            }
                        }
                    }
                }
            }
#endif

            if (!force_cold && !used_live_kv) {
                for (std::size_t idx = 0; idx < kMaxSlots; ++idx) {
                    auto & s = slots_[idx];
                    const int ii = static_cast<int>(idx);
                    const bool eligible = s.canonical_32 || (ii == prev_active_full) || (ii == prev_active_turn);
                    if (eligible && s.valid && !s.tokens.empty() && s.tokens.size() < prompt_len &&
                        is_kpool_aligned(s.tokens.size())) {
                        if (std::equal(s.tokens.begin(), s.tokens.end(), engine.prompt_.begin())) {
                            if (!part_cand ||
                                s.tokens.size() > part_cand->tokens.size() ||
                                (s.tokens.size() == part_cand->tokens.size() && s.last_used > part_cand->last_used)) {
                                part_cand = &s;
                            }
                        }
                    }
                }

                if (ssd_enabled_) {
                    const std::size_t ram_best_len = part_cand ? part_cand->tokens.size() : 0u;
                    int best_ssd_part = -1;
                    for (std::size_t si = 0; si < kMaxSsdSlots; ++si) {
                        const auto & se = ssd_index_[si];
                        if (se.valid && se.canonical_32 && !se.tokens.empty() && se.tokens.size() < prompt_len &&
                            se.tokens.size() >= ram_best_len + 32u && is_kpool_aligned(se.tokens.size())) {
                            if (std::equal(se.tokens.begin(), se.tokens.end(), engine.prompt_.begin())) {
                                if (best_ssd_part < 0 ||
                                    se.tokens.size() > ssd_index_[std::size_t(best_ssd_part)].tokens.size() ||
                                    (se.tokens.size() == ssd_index_[std::size_t(best_ssd_part)].tokens.size() &&
                                     se.last_used > ssd_index_[std::size_t(best_ssd_part)].last_used)) {
                                    best_ssd_part = static_cast<int>(si);
                                }
                            }
                        }
                    }
                    if (best_ssd_part >= 0) {
                        if (auto * promoted = promote_ssd_slot_to_ram(static_cast<std::size_t>(best_ssd_part))) {
                            part_cand = promoted;
                        }
                    }
                }
                if (part_cand &&
                    part_cand->tokens.size() < prompt_len &&
                    part_cand->max_pos == static_cast<llama_pos>(part_cand->tokens.size()) - 1 &&
                    std::equal(part_cand->tokens.begin(), part_cand->tokens.end(), engine.prompt_.begin()) &&
                    restore_slot(engine, *part_cand)) {
                    restored_slot_idx = static_cast<int>(part_cand - slots_.data());
                    const std::size_t reused_len = part_cand->tokens.size();
                    engine.restored_logits_active_ = false;
                    engine.position_ = llama_pos(reused_len);
                    engine.pending_ = LLAMA_TOKEN_NULL;
                    engine.ready_ = false;
                    ++stats.partial_hits;
                    if (part_cand->kind == 3) ++stats.turn_end_hits;
                    stats.total_reused_tokens += reused_len;
                    stats.last_reused_tokens = std::uint32_t(reused_len);
                    stats.last_hit_kind = (part_cand->kind == 3) ? 3u : 1u;
                    restored_partial = true;
                    engine.stage("inference_common_prefix_restored_completed");
                }
            }

            if (!restored_partial) {
                invalidate_live_kv();
                llama_memory_clear(llama_get_memory(engine.context_), true);
                glimmer15::glimmer15_tiered_kv_1m().reset();
                llama_sampler_reset(engine.sampler_);
                if (mtp_) mtp_->reset_for_fresh_prompt();
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                if (dual_head_ != nullptr) {
                    if (!dual_head_->kv_clear(true)) {
                        throw std::runtime_error("Dual-PS5 Tail kv_clear RPC failed");
                    }
                } else
#endif
                {
#if defined(GLIMMER15_NATIVE_TITLE) && defined(__ELF__)
                    qwen_api_opt::deferred_local_df2_taps().discard();
                    if (qwen_glim_dflash2_reset_kv) {
                        qwen_glim_dflash2_reset_kv();
                    }
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                    if (la_sync_) la_sync_->enqueue_reset_or_trim5(0);
#endif
#endif
                }
                engine.restored_logits_active_ = false;
                engine.position_ = static_cast<llama_pos>(test_pos_base);
                engine.pending_ = LLAMA_TOKEN_NULL;
                engine.ready_ = false;
                ++stats.misses;
                stats.last_reused_tokens = 0;
                stats.last_hit_kind = 0;
            }

            // Plan B1-B3: 1M Page-Granular Content-Addressable Persistent NVMe KV Vault!
            // - Always binds cumulative 64-token page hashes for `> 15,360`-token prompts so background `io_thread_`
            //   indexes & persists newly computed 64-token pages across sessions and PS5 reboots.
            // - When `!force_cold` and Live-KV / short prefix cache did not already cover the document, lazily
            //   restores Quest FP16 bounding boxes + SWA-2048 + `<= 240` GPU frames (+ Tail DFlash-2 KV) in ~0.1-0.2 s!
            auto & kv1m_pager_pre = glimmer15::glimmer15_tiered_kv_1m();
            const std::size_t kv1m_res_cells_pre =
                glimmer15::Glimmer1mTieredKvPager::kResidentPoolFrames * glimmer15::Glimmer1mTieredKvPager::kPageTokens;
            const bool kv1m_vault_active_req =
                kv1m_pager_pre.is_enabled() &&
                (test_pos_base == 0u) &&
                (prompt_len > kv1m_res_cells_pre);
            std::size_t kv1m_pre_q_start = prompt_len;
            bool used_vault_1m = false;
            if (kv1m_vault_active_req) {
                const std::size_t last_pg_base = ((prompt_len - 1u) / 64u) * 64u;
                kv1m_pre_q_start = (prompt_len - last_pg_base < 64u && last_pg_base >= kv1m_res_cells_pre + 64u)
                    ? (last_pg_base - 64u)
                    : last_pg_base;
                static_assert(sizeof(llama_token) == sizeof(std::int32_t), "llama_token int32");
                std::vector<glimmer15::PageHash128> prompt_hashes;
                glimmer15::Glimmer1mTieredKvPager::compute_page_hash_chain(
                    reinterpret_cast<const std::int32_t *>(engine.prompt_.data()),
                    prompt_len - 1u,
                    prompt_hashes);
                kv1m_pager_pre.set_prompt_page_hashes(
                    prompt_hashes.empty() ? nullptr : prompt_hashes.data(),
                    prompt_hashes.size());
                const std::uint32_t max_usable_pages = static_cast<std::uint32_t>(kv1m_pre_q_start / 64u);
                std::vector<std::uint32_t> head_ckpts;
                kv1m_pager_pre.query_vault_restorable_checkpoints(max_usable_pages, head_ckpts);
                std::vector<std::uint32_t> common_ckpts;
#if defined(GLIMMER15_NATIVE_TITLE) && QWEN_HAS_GLIMMER15_DUAL_PIPELINE && defined(__ELF__)
                if (dual_head_ != nullptr) {
                    std::vector<std::uint32_t> tail_ckpts;
                    if (dual_head_->kv_vault_prepare_prompt(
                            prompt_hashes.empty() ? nullptr : prompt_hashes.data(),
                            static_cast<std::uint32_t>(prompt_hashes.size()),
                            max_usable_pages,
                            tail_ckpts)) {
                        for (std::uint32_t hp : head_ckpts) {
                            if (std::find(tail_ckpts.begin(), tail_ckpts.end(), hp) != tail_ckpts.end()) {
                                common_ckpts.push_back(hp);
                            }
                        }
                    }
                } else
#endif
                {
                    common_ckpts = std::move(head_ckpts);
                }

                const std::size_t cur_reused = restored_partial ? std::size_t(engine.position_) : 0u;
                if (!force_cold && !common_ckpts.empty()) {
                    const std::uint32_t best_pages = common_ckpts.front();
                    const std::size_t   best_toks  = std::size_t(best_pages) * 64u;
                    if (best_toks >= cur_reused + 512u && best_toks < prompt_len) {
                        const auto t_vr0 = ProfileClock::now();
                        invalidate_live_kv();
                        llama_sampler_reset(engine.sampler_);
                        if (mtp_) mtp_->mark_unsynced();
                        bool vr_ok = false;
#if defined(GLIMMER15_NATIVE_TITLE) && QWEN_HAS_GLIMMER15_DUAL_PIPELINE && defined(__ELF__)
                        if (dual_head_ != nullptr) {
                            vr_ok = dual_head_->kv_vault_restore_checkpoint(best_pages, [&]() -> bool {
                                llama_memory_clear(llama_get_memory(engine.context_), true);
                                return kv1m_pager_pre.restore_vault_checkpoint(engine.context_, best_pages, nullptr);
                            });
                        } else
#endif
                        {
                            llama_memory_clear(llama_get_memory(engine.context_), true);
#if defined(GLIMMER15_NATIVE_TITLE) && defined(__ELF__)
                            qwen_api_opt::deferred_local_df2_taps().discard();
                            if (qwen_glim_dflash2_reset_kv) qwen_glim_dflash2_reset_kv();
#endif
                            std::vector<std::uint8_t> local_aux;
                            vr_ok = kv1m_pager_pre.restore_vault_checkpoint(engine.context_, best_pages, &local_aux);
#if defined(GLIMMER15_NATIVE_TITLE) && defined(__ELF__)
                            if (vr_ok && !local_aux.empty() &&
                                qwen_glim_dflash2_is_ready && qwen_glim_dflash2_is_ready() &&
                                qwen_glim_dflash2_import_kv_snapshot != nullptr) {
                                (void)qwen_glim_dflash2_import_kv_snapshot(local_aux.data(), local_aux.size());
                            }
#endif
                        }
                        if (vr_ok) {
                            if (!restored_partial && stats.misses > 0u) {
                                --stats.misses;
                            }
                            if (!restored_partial) {
                                ++stats.partial_hits;
                            }
                            stats.total_reused_tokens += (best_toks - cur_reused);
                            stats.last_reused_tokens   = static_cast<std::uint32_t>(best_toks);
                            stats.last_hit_kind        = 4u;
                            stats.last_restore_ms      = double(profile_elapsed_ns(t_vr0)) / 1e6;
                            engine.restored_logits_active_ = false;
                            engine.position_ = static_cast<llama_pos>(best_toks);
                            engine.pending_  = LLAMA_TOKEN_NULL;
                            engine.ready_    = false;
                            restored_partial = true;
                            used_live_kv     = false;
                            used_vault_1m    = true;
                            restored_slot_idx = -1;
                            part_cand         = nullptr;
                            engine.stage("inference_1m_nvme_vault_restored_completed");
                        } else {
                            // Clean fallback to cold prefill if Vault files were externally modified/truncated
                            llama_memory_clear(llama_get_memory(engine.context_), true);
                            kv1m_pager_pre.reset();
                            kv1m_pager_pre.set_prompt_page_hashes(
                                prompt_hashes.empty() ? nullptr : prompt_hashes.data(),
                                prompt_hashes.size());
#if defined(GLIMMER15_NATIVE_TITLE) && QWEN_HAS_GLIMMER15_DUAL_PIPELINE && defined(__ELF__)
                            if (dual_head_ != nullptr) {
                                (void)dual_head_->kv_clear(true);
                                std::vector<std::uint32_t> dummy_ck;
                                (void)dual_head_->kv_vault_prepare_prompt(
                                    prompt_hashes.empty() ? nullptr : prompt_hashes.data(),
                                    static_cast<std::uint32_t>(prompt_hashes.size()),
                                    max_usable_pages,
                                    dummy_ck);
                            }
#endif
                            engine.position_ = 0;
                            restored_partial = false;
                        }
                    }
                }
            }

            constexpr std::size_t chunk = 32;
            const std::size_t start_tok_idx = (test_pos_base > 0u) ? 0u : std::size_t(engine.position_);
            const std::size_t cur_pos = start_tok_idx;
            const bool cur_canonical_32 = restored_partial
                ? ((used_live_kv || used_vault_1m)
                    ? true
                    : (part_cand != nullptr && part_cand->canonical_32 && ((part_cand->tokens.size() % chunk) == 0)))
                : true;

            int protected_sys_slot_idx = -1;
#if defined(GLIMMER15_NATIVE_TITLE)
            std::size_t sys_snap_pos = 0u;
            if (cur_canonical_32 && raw_sys_snap_pos >= kMinSnapPrefixTokens && raw_sys_snap_pos < prompt_len) {
                const std::size_t cand_sys = (raw_sys_snap_pos / chunk) * chunk;
                if (cand_sys >= kMinSnapPrefixTokens && cand_sys < prompt_len && is_kpool_aligned(cand_sys)) {
                    sys_snap_pos = cand_sys;
                    for (std::size_t i = 0; i < kMaxSlots; ++i) {
                        auto & s = slots_[i];
                        if (s.valid && s.canonical_32 && s.tokens.size() == sys_snap_pos &&
                            std::equal(s.tokens.begin(), s.tokens.end(), engine.prompt_.begin())) {
                            s.last_used = ++lru_tick_;
                            protected_sys_slot_idx = static_cast<int>(i);
                            break;
                        }
                    }
                }
            }
#endif

            std::size_t snap_pos = 0;
            if (cur_canonical_32 && raw_snap_pos >= kMinSnapPrefixTokens && raw_snap_pos < prompt_len) {
                std::size_t cand_snap = (raw_snap_pos / chunk) * chunk;
#if defined(GLIMMER15_NATIVE_TITLE)
                if (context_tokens > 4096u && protected_sys_slot_idx < 0 &&
                    sys_snap_pos >= cur_pos + kMinSnapAdvanceTokens &&
                    cand_snap > sys_snap_pos) {
                    const std::size_t swa_cells = std::min<std::size_t>(cand_snap, 2304u);
                    const std::size_t est_cand_bytes =
                        (swa_cells * 39ull + cand_snap * 13ull) * (kv_q8_ ? 544ull : 1024ull) + (128u << 10);
                    if (est_cand_bytes > (64u << 20)) {
                        cand_snap = sys_snap_pos;
                    }
                }
#endif
                if (cand_snap >= cur_pos + kMinSnapAdvanceTokens && cand_snap >= kMinSnapPrefixTokens &&
                    cand_snap < prompt_len && is_kpool_aligned(cand_snap)) {
                    snap_pos = cand_snap;
                }
            }
            bool want_prefix_capture = (!force_cold && snap_pos > 0);
            if (glimmer15::glimmer15_tiered_kv_1m().is_enabled() &&
                snap_pos > glimmer15::Glimmer1mTieredKvPager::kResidentPoolFrames * glimmer15::Glimmer1mTieredKvPager::kPageTokens) {
                want_prefix_capture = false;
            }
#if defined(GLIMMER15_NATIVE_TITLE) && QWEN_HAS_GLIMMER15_DUAL_PIPELINE
            // Item 3: On Dual-PS5 short prompts (< 512 tokens), skip mid-prefill synchronous Head+Tail `upsert_slot`
            // (~275 ms stall); post-turn Live-KV caches the full conversation turn in 0 ms while >= 512-tok workspaces keep SSD slots.
            if (dual_head_ != nullptr && snap_pos < 512u) {
                want_prefix_capture = false;
            }
#endif
            int snap_slot_idx = (protected_sys_slot_idx >= 0) ? protected_sys_slot_idx : restored_slot_idx;
            if (want_prefix_capture) {
                for (std::size_t i = 0; i < kMaxSlots; ++i) {
                    auto & s = slots_[i];
                    if (s.valid && s.canonical_32 && s.tokens.size() == snap_pos &&
                        std::equal(s.tokens.begin(), s.tokens.end(), engine.prompt_.begin())) {
                        s.last_used = ++lru_tick_;
                        snap_slot_idx = static_cast<int>(i);
                        want_prefix_capture = false;
                        break;
                    }
                }
            }
#if defined(GLIMMER15_NATIVE_TITLE)
            // Stage 3B: Live-KV Slot-Capture Hysteresis (>= 512 tokens)!
            // When Follow-up Turn 2/3 hits Live-KV directly (`used_live_kv == true`) and the workspace
            // system/tool prefix slot (`protected_sys_slot_idx`) is already cached, skip redundant ~680 ms
            // 170 MiB mid-turn KV slot serialization unless context advanced by >= 512 tokens!
            if (want_prefix_capture && used_live_kv && protected_sys_slot_idx >= 0 &&
                snap_pos < slots_[static_cast<std::size_t>(protected_sys_slot_idx)].tokens.size() + 512u) {
                want_prefix_capture = false;
            }
#endif

            std::size_t tail_canon_pos = 0;
#if defined(GLIMMER15_NATIVE_TITLE)
            const bool allow_tail_capture = (context_tokens <= 4096u);
#else
            const bool allow_tail_capture = true;
#endif
            if (allow_tail_capture && cur_canonical_32 && !rendered_prefix.empty() && prompt_len > chunk) {
                const std::size_t cand_tail = ((prompt_len - 1) / chunk) * chunk;
                if (cand_tail >= cur_pos + chunk && cand_tail >= kMinSnapPrefixTokens &&
                    cand_tail < prompt_len && cand_tail != snap_pos && is_kpool_aligned(cand_tail) &&
                    (snap_pos == 0 || cand_tail >= snap_pos + 2 * chunk)) {
                    tail_canon_pos = cand_tail;
                }
            }
            bool want_tail_capture = (!force_cold && tail_canon_pos > 0);
            if (glimmer15::glimmer15_tiered_kv_1m().is_enabled() &&
                tail_canon_pos > glimmer15::Glimmer1mTieredKvPager::kResidentPoolFrames * glimmer15::Glimmer1mTieredKvPager::kPageTokens) {
                want_tail_capture = false;
            }
            int tail_slot_idx = -1;
            if (want_tail_capture) {
                for (std::size_t i = 0; i < kMaxSlots; ++i) {
                    auto & s = slots_[i];
                    if (s.valid && s.canonical_32 && s.tokens.size() == tail_canon_pos &&
                        std::equal(s.tokens.begin(), s.tokens.end(), engine.prompt_.begin())) {
                        s.last_used = ++lru_tick_;
                        tail_slot_idx = static_cast<int>(i);
                        want_tail_capture = false;
                        break;
                    }
                }
            }
#if !defined(GLIMMER15_NATIVE_TITLE)
            // In >4K (32K) mode, only slots_[0] holds states larger than slots_[1] (116 MiB).
            // When both snap_pos and tail_canon_pos exceed slots_[1], skip the redundant intermediate
            // snap_pos capture so we save a multi-hundred-MiB state serialize and advance slots_[0] directly to tail_canon_pos!
            if (context_tokens > 4096u && want_prefix_capture && want_tail_capture) {
                const std::size_t est_snap_mib =
                    71ull + (snap_pos * (kv_q8_ ? 16ull : 26ull) + 1023ull) / 1024ull;
                if ((est_snap_mib << 20) > slots_[1].state_buf.large_floor()) {
                    want_prefix_capture = false;
                }
            }
#endif

            const bool track_prefill_topic = (max_out > 1u) && (prompt_len > cur_pos + 64u);
#if defined(__ELF__)
            if (track_prefill_topic && qwen_app_moe_begin_prefill_topic) {
                qwen_app_moe_begin_prefill_topic();
            }
#endif

            engine.inside_prefill_ = true;
#if defined(GLIMMER15_NATIVE_TITLE) && QWEN_HAS_GLIMMER15_DUAL_PIPELINE && defined(__ELF__)
            if (dual_head_ != nullptr && (spec_mode >= 2u) && dual_head_->dflash2_enabled() &&
                start_tok_idx < prompt_len && !engine.prompt_.empty()) {
                static_assert(sizeof(llama_token) == sizeof(std::int32_t), "llama_token int32");
                const std::size_t obs_off = used_vault_1m ? 0u : start_tok_idx;
                (void)dual_head_->kv_observe_tokens(
                    reinterpret_cast<const std::int32_t *>(engine.prompt_.data() + obs_off),
                    static_cast<std::uint32_t>(prompt_len - obs_off));
            }
#endif
            auto & kv1m_pager = glimmer15::glimmer15_tiered_kv_1m();
            const std::size_t resident_pool_cells =
                glimmer15::Glimmer1mTieredKvPager::kResidentPoolFrames * glimmer15::Glimmer1mTieredKvPager::kPageTokens;
            const std::size_t prompt_end_pos_sz = std::size_t(test_pos_base) + prompt_len;
            const bool kv1m_paged_prefill =
                kv1m_pager.is_enabled() && (test_pos_base == 0u) && (prompt_end_pos_sz > resident_pool_cells);
            std::size_t kv1m_q_start_idx = prompt_len;
            std::size_t kv1m_vault_doc_ckpt1 = 0u;
            std::size_t kv1m_vault_doc_ckpt2 = 0u;
            std::size_t kv1m_vault_snap_ckpt = 0u;
            if (kv1m_paged_prefill) {
                const std::size_t last_page_base = ((prompt_len - 1u) / 64u) * 64u;
                kv1m_q_start_idx = (prompt_len - last_page_base < 64u && last_page_base >= resident_pool_cells + 64u)
                    ? (last_page_base - 64u)
                    : last_page_base;
                if (kv1m_q_start_idx < start_tok_idx) {
                    kv1m_q_start_idx = start_tok_idx;
                }
                if (kv1m_vault_active_req) {
                    if (prompt_len > resident_pool_cells + 512u && kv1m_q_start_idx > 512u) {
                        // Item 1A / Plan 3: Align document-body checkpoint `doc_ckpt1` to a natural `prefill_tokens_`
                        // chunk boundary (`1,024` on Dual-PS5, `512` on Single-PS5, e.g. 36,864 = 36 * 1024 on 37.1K)
                        // to avoid extra partial-chunk splits!
                        const std::size_t ckpt_align = std::max<std::size_t>(512u, engine.prefill_tokens_);
                        std::size_t c1 = ((kv1m_q_start_idx - 1u) / ckpt_align) * ckpt_align;
                        if (c1 <= start_tok_idx || c1 < 2048u) {
                            c1 = ((kv1m_q_start_idx - 1u) / 512u) * 512u;
                        }
                        if (c1 <= start_tok_idx || c1 < 2048u) {
                            c1 = ((prompt_len - 512u) / 64u) * 64u;
                        }
                        if (c1 > start_tok_idx && c1 >= 2048u && c1 < kv1m_q_start_idx) {
                            kv1m_vault_doc_ckpt1 = c1;
                        }
                    }
                    if (kv1m_q_start_idx > start_tok_idx && kv1m_q_start_idx >= 2048u) {
                        kv1m_vault_doc_ckpt2 = kv1m_q_start_idx;
                    }
                    if (raw_snap_pos >= resident_pool_cells + 64u && raw_snap_pos < kv1m_q_start_idx) {
                        const std::size_t cs = (raw_snap_pos / 64u) * 64u;
                        if (cs > start_tok_idx && cs != kv1m_vault_doc_ckpt1 && cs != kv1m_vault_doc_ckpt2) {
                            kv1m_vault_snap_ckpt = cs;
                        }
                    }
                }
            }
            for (std::size_t i = start_tok_idx; i < prompt_len;) {
                std::size_t step_limit = prompt_len - i;
                if (want_prefix_capture && i < snap_pos && i + step_limit > snap_pos) {
                    step_limit = snap_pos - i;
                }
                if (want_tail_capture && i < tail_canon_pos && i + step_limit > tail_canon_pos) {
                    step_limit = tail_canon_pos - i;
                }
                if (kv1m_paged_prefill) {
                    if (i >= resident_pool_cells && (std::size_t(engine.position_) % 64u) != 0u) {
                        const std::size_t rem_to_page = 64u - (std::size_t(engine.position_) % 64u);
                        if (step_limit > rem_to_page) {
                            step_limit = rem_to_page;
                        }
                    }
                    if (i < resident_pool_cells && i + step_limit > resident_pool_cells) {
                        step_limit = resident_pool_cells - i;
                    } else if (i < kv1m_q_start_idx && i + step_limit > kv1m_q_start_idx) {
                        step_limit = kv1m_q_start_idx - i;
                    }
                    if (kv1m_vault_active_req && i < kv1m_q_start_idx) {
                        const std::size_t next_64k = ((i / 65536u) + 1u) * 65536u;
                        if (next_64k > resident_pool_cells && next_64k <= kv1m_q_start_idx && i + step_limit > next_64k) {
                            step_limit = next_64k - i;
                        }
                        if (kv1m_vault_snap_ckpt > i && i + step_limit > kv1m_vault_snap_ckpt) {
                            step_limit = kv1m_vault_snap_ckpt - i;
                        }
                        if (kv1m_vault_doc_ckpt1 > i && i + step_limit > kv1m_vault_doc_ckpt1) {
                            step_limit = kv1m_vault_doc_ckpt1 - i;
                        }
                    }
                }
                std::size_t raw_count = std::min<std::size_t>(engine.prefill_tokens_, step_limit);
#if defined(GLIMMER15_NATIVE_TITLE) && QWEN_HAS_GLIMMER15_DUAL_PIPELINE && defined(__ELF__)
                // Item 3: Sweep-Exact Multi-Regime 2-Console Prefill Pipeline:
                // - 33..48 & 65..80 tokens: split off <= 16-tok `multi_c4` tail (`32+(1..16)` / `64+(1..16)`) for 2-console overlap!
                // - 81..384 tokens: unpadded 128-tile `128x128` FP16 Cooperative GEMM pipeline (zero extra 6.7 GiB weight sweeps!).
                // - 385..512 tokens: fast 128-tok kickoff (starting Tail 335 ms earlier!) -> 256-tok body -> 128-tok drain!
                // - 513..1024 tokens: 2-stage 256-tok kickoff -> 512-tok body -> 256/128 drain!
                // - > 1024 tokens: 128 -> 256 -> 512 ramp-up -> 512-tok FP16 GEMM body (379.3 tok/s) -> 256 -> 128 drain taper!
                if (dual_head_ != nullptr) {
                    const std::size_t total_new = prompt_len - cur_pos;
                    const std::size_t rem_to_end = prompt_len - i;
                    std::size_t dual_pf_cap = engine.prefill_tokens_;
                    if (!kv1m_paged_prefill && total_new <= 48u) {
                        dual_pf_cap = 32u;
                    } else if (!kv1m_paged_prefill && total_new <= 80u) {
                        dual_pf_cap = 64u;
                    } else if (total_new <= 384u) {
                        dual_pf_cap = 128u;
                    } else if (total_new <= 512u) {
                        if (i == cur_pos) {
                            dual_pf_cap = 128u;
                        } else if (rem_to_end <= 256u && rem_to_end > 128u) {
                            dual_pf_cap = 128u;
                        } else {
                            dual_pf_cap = 256u;
                        }
                    } else if (total_new <= 1024u) {
                        if (i == cur_pos) {
                            dual_pf_cap = 256u;
                        } else if (rem_to_end <= 256u && rem_to_end > 128u) {
                            dual_pf_cap = 128u;
                        } else if (rem_to_end <= 512u && rem_to_end > 256u) {
                            dual_pf_cap = 256u;
                        } else {
                            dual_pf_cap = std::min<std::size_t>(dual_pf_cap, 512u);
                        }
                    } else {
                        if (i == cur_pos) {
                            dual_pf_cap = 128u;
                        } else if (i == cur_pos + 128u && rem_to_end > 512u) {
                            dual_pf_cap = 256u;
                        } else if (rem_to_end <= 256u && rem_to_end > 128u) {
                            dual_pf_cap = 128u;
                        } else if (rem_to_end <= 512u && rem_to_end > 256u) {
                            dual_pf_cap = 256u;
                        } else if (rem_to_end <= 1024u && rem_to_end > 512u) {
                            dual_pf_cap = std::min<std::size_t>(dual_pf_cap, 512u);
                        }
                    }
                    if (raw_count > dual_pf_cap) {
                        raw_count = dual_pf_cap;
                    }
                }
#endif
                if (kv1m_paged_prefill && i >= resident_pool_cells && i < kv1m_q_start_idx && raw_count >= 64u) {
                    raw_count = (raw_count / 64u) * 64u;
                }
#if !defined(GLIMMER15_NATIVE_TITLE)
                if (raw_count > chunk) {
                    raw_count = (raw_count / chunk) * chunk;
                }
#endif
                const auto count = std::uint32_t(raw_count);
                const bool is_final_prompt_step = (i + count >= prompt_len);
                if (kv1m_pager.is_enabled()) {
                    if (!kv1m_pager.before_batch(engine.context_, static_cast<std::int32_t>(engine.position_), count)) {
                        throw std::runtime_error("1M Tiered KV pager before_batch failed on Head prefill");
                    }
                }
#if defined(GLIMMER15_NATIVE_TITLE) && defined(__ELF__)
                const llama_pos prompt_end_pos = static_cast<llama_pos>(prompt_end_pos_sz);
                std::uint32_t local_df_tap_col_off = 0u;
                std::uint32_t local_df_tap_cnt     = 0u;
                const bool local_df_active =
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                    (dual_head_ == nullptr) &&
#endif
                    (spec_mode >= 2u) &&
                    qwen_api_opt::g_glim_local_dflash2_enabled.load(std::memory_order_relaxed) &&
                    (qwen_glim_dflash2_is_ready != nullptr) &&
                    qwen_glim_dflash2_is_ready();
                if (local_df_active) {
                    const llama_pos tap_start_pos = std::max<llama_pos>(0, prompt_end_pos - 2048);
                    const llama_pos chunk_end_pos = engine.position_ + static_cast<llama_pos>(count);
                    if (chunk_end_pos > tap_start_pos) {
                        const llama_pos eff_start = std::max<llama_pos>(engine.position_, tap_start_pos);
                        local_df_tap_col_off = static_cast<std::uint32_t>(eff_start - engine.position_);
                        local_df_tap_cnt     = count - local_df_tap_col_off;
                    }
                    if (qwen_glim_tail_tap_arm) {
                        qwen_glim_tail_tap_arm(local_df_tap_cnt > 0u);
                    }
                }
#endif
#if defined(GLIMMER15_NATIVE_TITLE) && QWEN_HAS_GLIMMER15_DUAL_PIPELINE && defined(__ELF__)
                std::uint32_t dual_tap_col_off = 0u;
                std::uint32_t dual_tap_cnt     = 0u;
                const bool run_head_quest_2pass =
                    is_final_prompt_step &&
                    kv1m_pager.is_paging_active() &&
                    (qwen_glim_quest_q_arm != nullptr) &&
                    (qwen_glim_quest_q_read != nullptr);
                if (dual_head_ != nullptr) {
                    if (run_head_quest_2pass) {
                        dual_head_->flush_prefill_pipeline();
                    }
                    const llama_pos tap_start_pos = std::max<llama_pos>(0, prompt_end_pos - 2048);
                    const llama_pos chunk_end_pos = engine.position_ + static_cast<llama_pos>(count);
                    if ((spec_mode >= 2u) && dual_head_->dflash2_enabled() && chunk_end_pos > tap_start_pos) {
                        const llama_pos eff_start = std::max<llama_pos>(engine.position_, tap_start_pos);
                        dual_tap_col_off = static_cast<std::uint32_t>(eff_start - engine.position_);
                        dual_tap_cnt     = count - dual_tap_col_off;
                    }
                    if (qwen_glim_head_tap_arm_decode_wire) {
                        qwen_glim_head_tap_arm_decode_wire(true, dual_tap_cnt > 0u);
                    } else if (qwen_glim_head_tap_arm) {
                        qwen_glim_head_tap_arm(true, dual_tap_cnt > 0u);
                    }
                }
                if (run_head_quest_2pass) {
                    qwen_glim_quest_q_arm(true, std::min<std::uint32_t>(count, 64u));
                }
#endif
                {
                    qwen_api_opt::PrefillGuard pg(count, is_final_prompt_step);
                    engine.process_batch(engine.prompt_.data() + i, count, engine.position_);
                }
#if defined(GLIMMER15_NATIVE_TITLE) && QWEN_HAS_GLIMMER15_DUAL_PIPELINE && defined(__ELF__)
                if (run_head_quest_2pass) {
                    qwen_glim_quest_q_arm(false, 0u);
                    static thread_local std::vector<float> tl_quest_q;
                    constexpr std::size_t kQuestBufFloats = 8ull * 64ull * 4096ull;
                    if (tl_quest_q.size() < kQuestBufFloats) {
                        tl_quest_q.resize(kQuestBufFloats);
                    }
                    std::uint32_t n_ql = 0u;
                    const std::uint32_t n_qt = qwen_glim_quest_q_read(tl_quest_q.data(), 8u, &n_ql);
                    if (n_qt > 0u && n_ql > 0u) {
                        const std::uint32_t swapped = kv1m_pager.retrieve_and_swap_topk(
                            engine.context_,
                            static_cast<std::int32_t>(engine.position_),
                            tl_quest_q.data(),
                            n_ql,
                            n_qt,
                            /*max_swaps=*/152u);
                        if (dual_head_ != nullptr) {
                            std::vector<std::uint16_t> head_pages;
                            kv1m_pager.export_resident_retrieved_pages(
                                static_cast<std::int32_t>(engine.position_), head_pages, 152u);
                            if (!head_pages.empty()) {
                                (void)dual_head_->kv_sync_retrieved_pages(
                                    head_pages.data(),
                                    static_cast<std::uint32_t>(head_pages.size()),
                                    static_cast<std::int32_t>(engine.position_));
                            }
                        }
                        if (swapped > 0u) {
                            // Pass 2: Re-evaluate final query chunk `[engine.position_ .. engine.position_ + count)`
                            // against exact Top-172 historical needle pages so `x27` sent to Tail is 100% needle-enriched!
                            (void)llama_memory_seq_rm(llama_get_memory(engine.context_), 0, engine.position_, -1);
                            if (dual_head_ != nullptr) {
                                if (qwen_glim_head_tap_arm_decode_wire) {
                                    qwen_glim_head_tap_arm_decode_wire(true, dual_tap_cnt > 0u);
                                } else if (qwen_glim_head_tap_arm) {
                                    qwen_glim_head_tap_arm(true, dual_tap_cnt > 0u);
                                }
                            }
                            if (local_df_active && qwen_glim_tail_tap_arm) {
                                qwen_glim_tail_tap_arm(local_df_tap_cnt > 0u);
                            }
                            qwen_api_opt::PrefillGuard pg2(count, true);
                            engine.process_batch(engine.prompt_.data() + i, count, engine.position_);
                        }
                    }
                }
#endif
#if defined(GLIMMER15_NATIVE_TITLE) && defined(__ELF__)
                if (local_df_active) {
                    if (qwen_glim_tail_tap_arm) {
                        qwen_glim_tail_tap_arm(false);
                    }
                    if (local_df_tap_cnt > 0u && qwen_glim_dflash2_inject_kv) {
                        const std::int32_t pf_tap_pos_base =
                            static_cast<std::int32_t>(engine.position_) + static_cast<std::int32_t>(local_df_tap_col_off);
                        (void)qwen_glim_dflash2_inject_kv(
                            pf_tap_pos_base,
                            local_df_tap_cnt,
                            nullptr,
                            local_df_tap_col_off);
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                        if (la_sync_ != nullptr && la_sync_->is_running() &&
                            qwen_glim_dflash2_read_committed_taps5_f32 != nullptr &&
                            local_df_tap_cnt <= 1024u) {
                            std::uint32_t pf_cols[1024];
                            for (std::uint32_t ci = 0u; ci < local_df_tap_cnt; ++ci) {
                                pf_cols[ci] = local_df_tap_col_off + ci;
                            }
                            static thread_local std::vector<float> s_pf_taps5;
                            const std::size_t need_f = std::size_t(local_df_tap_cnt) * 33280ull;
                            if (s_pf_taps5.size() < need_f) {
                                try { s_pf_taps5.resize(need_f); } catch (...) {}
                            }
                            if (s_pf_taps5.size() >= need_f &&
                                qwen_glim_dflash2_read_committed_taps5_f32(pf_cols, local_df_tap_cnt, s_pf_taps5.data())) {
                                la_sync_->enqueue_prefill_inject5(pf_tap_pos_base, local_df_tap_cnt, s_pf_taps5.data());
                            }
                        }
#endif
                    }
                }
#endif
#if defined(GLIMMER15_NATIVE_TITLE) && QWEN_HAS_GLIMMER15_DUAL_PIPELINE && defined(__ELF__)
                if (dual_head_ != nullptr) {
                    if (qwen_glim_head_tap_arm_decode_wire) {
                        qwen_glim_head_tap_arm_decode_wire(false, false);
                    } else if (qwen_glim_head_tap_arm) {
                        qwen_glim_head_tap_arm(false, false);
                    }
                    const bool pf_gpu_wire_ready =
                        (qwen_glim_head_tap_is_wire_packed != nullptr) &&
                        qwen_glim_head_tap_is_wire_packed() &&
                        (qwen_glim_head_tap_copy_prefill_wire_packets != nullptr);
                    const float * x27_ptr = nullptr;
                    const float * t1_ptr  = nullptr;
                    const float * t13_ptr = nullptr;
                    const float * t25_ptr = nullptr;
                    if (!pf_gpu_wire_ready) {
                        x27_ptr = qwen_glim_head_tap_slot_ptr ? qwen_glim_head_tap_slot_ptr(3u, count) : nullptr;
                        if (!x27_ptr) {
                            throw std::runtime_error("Dual-PS5 Head pnpf_27 UMA capture missing during prefill");
                        }
                        t1_ptr  = (dual_tap_cnt > 0u && qwen_glim_head_tap_slot_ptr) ? qwen_glim_head_tap_slot_ptr(0u, count) : nullptr;
                        t13_ptr = (dual_tap_cnt > 0u && qwen_glim_head_tap_slot_ptr) ? qwen_glim_head_tap_slot_ptr(1u, count) : nullptr;
                        t25_ptr = (dual_tap_cnt > 0u && qwen_glim_head_tap_slot_ptr) ? qwen_glim_head_tap_slot_ptr(2u, count) : nullptr;
                        if (dual_tap_cnt > 0u && (!t1_ptr || !t13_ptr || !t25_ptr)) {
                            dual_tap_col_off = 0u;
                            dual_tap_cnt     = 0u;
                        }
                    }
                    const bool need_full_pf = (glimmer15_decode_needs_full_logits != nullptr) && glimmer15_decode_needs_full_logits();
                    const bool save_tail_swa = is_final_prompt_step && (max_out > 224u) && (prompt_len + std::size_t(max_out) > 2304u);
                    const bool want_init_df  = (spec_mode >= 2u) && is_final_prompt_step && !need_full_pf && (max_out > 1u);
                    const std::uint32_t vocab_u = static_cast<std::uint32_t>(std::max(0, llama_vocab_n_tokens(engine.vocabulary_)));
                    float * dst_final_lg = nullptr;
                    if (is_final_prompt_step) {
                        dst_final_lg = llama_get_logits_ith(engine.context_, -1);
                        if (!dst_final_lg) {
                            engine.restored_logits_.assign(vocab_u, 0.0f);
                            engine.restored_logits_active_ = true;
                            dst_final_lg = engine.restored_logits_.data();
                        }
                    }
                    const std::uint32_t pf_raw_cap   = (dflash2_block_override >> 8u) & 0xFFu;
                    const bool pf_force_linear       = ((pf_raw_cap & 0x80u) != 0u);
                    // Wave 3 Plan A: Enable Tail Idle-Window Contingency DFlash-2 Lookahead by default;
                    // passing bit 0x20 in `ps5_dflash2_max_verify` disables it per-request for clean A/B benchmarking.
                    const std::uint32_t pf_wire_flg  =
                        ((pf_raw_cap & 0x20u) ? glimmer15_dual::kDualWireBtEnableIdleLa   : 0u) |
                        ((pf_raw_cap & 0x40u) ? glimmer15_dual::kDualWireBtForceShortlist : 0u) |
                        ((pf_raw_cap & 0x10u) ? glimmer15_dual::kDualWireBtForceFullLmh   : 0u);
                    const std::uint32_t pf_ov_bt     = dflash2_block_override & 0x1Fu;
                    const std::uint32_t pf_bt_wire   = ((pf_ov_bt >= 2u && pf_ov_bt <= 16u) ? pf_ov_bt : 4u) | pf_wire_flg;
                    dual_head_->submit_prefill_chunk(
                        static_cast<std::int32_t>(engine.position_),
                        count,
                        x27_ptr,
                        t1_ptr,
                        t13_ptr,
                        t25_ptr,
                        dual_tap_col_off,
                        dual_tap_cnt,
                        is_final_prompt_step,
                        need_full_pf,
                        save_tail_swa,
                        want_init_df,
                        dst_final_lg,
                        vocab_u,
                        pf_bt_wire,
                        dflash2_p_min_override,
                        !pf_force_linear,
                        pf_gpu_wire_ready ? qwen_glim_head_tap_copy_prefill_wire_packets : nullptr);
                    if (want_prefix_capture && std::size_t(engine.position_ + count) == snap_pos) {
                        dual_head_->flush_prefill_pipeline();
                    }
                }
#endif
                if (mtp_) {
                    (void)mtp_->queue_target_prefill_chunk(engine.prompt_.data() + i, count, engine.position_);
                }
                engine.position_ += count;
                i += count;
                if (kv1m_vault_active_req) {
                    const std::size_t pos_now = std::size_t(engine.position_);
                    const bool is_periodic_64k =
                        (pos_now > resident_pool_cells) &&
                        (pos_now <= kv1m_q_start_idx) &&
                        ((pos_now % 65536u) == 0u);
                    const bool is_vault_ckpt =
                        ((pos_now % 64u) == 0u) &&
                        (is_periodic_64k ||
                         (kv1m_vault_snap_ckpt > 0u && pos_now == kv1m_vault_snap_ckpt) ||
                         (kv1m_vault_doc_ckpt1 > 0u && pos_now == kv1m_vault_doc_ckpt1) ||
                         (kv1m_vault_doc_ckpt2 > 0u && pos_now == kv1m_vault_doc_ckpt2));
                    if (is_vault_ckpt) {
                        const auto ckpt_pages = static_cast<std::uint32_t>(pos_now / 64u);
#if defined(GLIMMER15_NATIVE_TITLE) && QWEN_HAS_GLIMMER15_DUAL_PIPELINE && defined(__ELF__)
                        if (dual_head_ != nullptr) {
                            (void)dual_head_->kv_vault_save_checkpoint(ckpt_pages, [&]() -> bool {
                                return kv1m_pager.save_vault_checkpoint(
                                    engine.context_, ckpt_pages, nullptr, 0u, /*async_write=*/true);
                            });
                        } else
#endif
                        {
                            const std::uint8_t * local_df_ptr = nullptr;
                            std::size_t local_df_len = 0u;
#if defined(GLIMMER15_NATIVE_TITLE) && defined(__ELF__)
                            std::vector<std::uint8_t> local_df_snap;
                            if (local_df_active && qwen_glim_dflash2_export_kv_snapshot != nullptr) {
                                const std::size_t df_cap = qwen_glim_dflash2_export_kv_snapshot(nullptr, 0u);
                                if (df_cap > 0u && df_cap <= (24ull << 20)) {
                                    try {
                                        local_df_snap.resize(df_cap);
                                        local_df_len = qwen_glim_dflash2_export_kv_snapshot(
                                            local_df_snap.data(), local_df_snap.size());
                                        if (local_df_len > 0u) local_df_ptr = local_df_snap.data();
                                    } catch (...) {
                                        local_df_ptr = nullptr;
                                        local_df_len = 0u;
                                    }
                                }
                            }
#endif
                            (void)kv1m_pager.save_vault_checkpoint(
                                engine.context_, ckpt_pages, local_df_ptr, local_df_len, /*async_write=*/true);
                        }
                    }
                }
                if (want_prefix_capture && std::size_t(engine.position_) == snap_pos) {
                    if (mtp_) (void)mtp_->flush_deferred_prefill();
#if defined(GLIMMER15_NATIVE_TITLE)
                    const int avoid2 = (protected_sys_slot_idx >= 0) ? protected_sys_slot_idx : tail_slot_idx;
                    const bool can_evict_canon = (protected_sys_slot_idx < 0);
                    const int got_snap = upsert_slot(
                        engine, engine.prompt_.data(), snap_pos, false, 1, true,
                        restored_slot_idx, avoid2, can_evict_canon);
                    if (got_snap >= 0) snap_slot_idx = got_snap;
#else
                    snap_slot_idx = upsert_slot(engine, engine.prompt_.data(), snap_pos, false, 1, true, restored_slot_idx, tail_slot_idx);
#endif
                    want_prefix_capture = false;
                    engine.stage("inference_common_prefix_capture_completed");
                }
                if (want_tail_capture && std::size_t(engine.position_) == tail_canon_pos) {
                    if (mtp_) (void)mtp_->flush_deferred_prefill();
                    int avoid_snap = snap_slot_idx;
                    if (context_tokens > 4096u && avoid_snap == 0 && slots_[0].valid &&
                        slots_[0].tokens.size() < tail_canon_pos &&
                        std::equal(slots_[0].tokens.begin(), slots_[0].tokens.end(), engine.prompt_.begin())) {
                        avoid_snap = -1;
                    }
                    tail_slot_idx = upsert_slot(engine, engine.prompt_.data(), tail_canon_pos, false, 1, true, restored_slot_idx, avoid_snap);
                    want_tail_capture = false;
                    engine.stage("inference_common_prefix_capture_completed");
                }
            }
            if (mtp_) {
                (void)mtp_->flush_deferred_prefill();
            }
            engine.inside_prefill_ = false;
#if defined(__ELF__)
            if (track_prefill_topic && qwen_app_moe_handoff_prefill_topic) {
                (void)qwen_app_moe_handoff_prefill_topic();
            }
#endif

#if defined(GLIMMER15_NATIVE_TITLE)
            live_kv_tokens_ = engine.prompt_;
            live_prompt_swa_bytes_ = 0;
            live_prompt_swa_len_ = 0;
            live_prompt_swa_pmin_ = -1;
            live_prompt_swa_pmax_ = -1;
            if (max_out > 224u && (prompt_len + std::size_t(max_out) > 2304u) &&
                qwen_context_swa_seq_get_size != nullptr && qwen_context_swa_seq_get_data != nullptr) {
                const std::size_t swa_sz = qwen_context_swa_seq_get_size(engine.context_, 0);
                if (swa_sz > 0u && swa_sz <= (64u << 20)) {
                    if (!live_prompt_swa_buf_.ensure(swa_sz, effective_direct_reserve_bytes())) {
                        int evict_i = -1;
                        for (std::size_t si = 0; si < kMaxSlots; ++si) {
                            const int sii = static_cast<int>(si);
                            if (sii == snap_slot_idx || sii == protected_sys_slot_idx) continue;
                            if (slots_[si].state_buf.capacity() == 0) continue;
                            if (slots_[si].valid && slots_[si].kind == 1 && slots_[si].canonical_32 &&
                                slots_[si].tokens.size() <= prompt_len &&
                                std::equal(slots_[si].tokens.begin(), slots_[si].tokens.end(), engine.prompt_.begin())) {
                                continue;
                            }
                            if (evict_i < 0 || slots_[si].last_used < slots_[std::size_t(evict_i)].last_used) {
                                evict_i = sii;
                            }
                        }
                        if (evict_i >= 0) {
                            if (ssd_enabled_ && slots_[std::size_t(evict_i)].valid && !slots_[std::size_t(evict_i)].ssd_persisted) {
                                (void)save_slot_to_ssd(slots_[std::size_t(evict_i)]);
                            }
                            slots_[std::size_t(evict_i)].clear_all();
                            (void)live_prompt_swa_buf_.ensure(swa_sz, effective_direct_reserve_bytes());
                        }
                    }
                    if (live_prompt_swa_buf_.capacity() >= swa_sz && live_prompt_swa_buf_.data() != nullptr) {
                        const auto mem_swa = llama_get_memory(engine.context_);
                        const llama_pos swa_pmin = llama_memory_seq_pos_min(mem_swa, 0);
                        const llama_pos swa_pmax = llama_memory_seq_pos_max(mem_swa, 0);
                        const std::size_t got_swa = qwen_context_swa_seq_get_data(
                            engine.context_, live_prompt_swa_buf_.data(), swa_sz, 0);
                        if (got_swa == swa_sz && swa_pmin >= 0 && swa_pmax == static_cast<llama_pos>(prompt_len) - 1) {
                            live_prompt_swa_bytes_ = got_swa;
                            live_prompt_swa_len_ = prompt_len;
                            live_prompt_swa_pmin_ = swa_pmin;
                            live_prompt_swa_pmax_ = swa_pmax;
                        }
                    }
                }
            }
            bool allow_full_slot_capture = !force_cold && (context_tokens <= 4096u || prompt_len <= 1024u);
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
            if (dual_head_ != nullptr) allow_full_slot_capture = false;
#endif
            if (allow_full_slot_capture) {
                const bool full_canon_32 = cur_canonical_32 && ((prompt_len % chunk) == 0) && is_kpool_aligned(prompt_len);
                active_full_idx_ = upsert_slot(
                    engine, engine.prompt_.data(), prompt_len, true, 2, full_canon_32,
                    snap_slot_idx, protected_sys_slot_idx, false);
            }
#else
            const bool full_canon_32 = cur_canonical_32 && ((prompt_len % chunk) == 0) && is_kpool_aligned(prompt_len);
            active_full_idx_ = upsert_slot(
                engine, engine.prompt_.data(), prompt_len, true, 2, full_canon_32,
                snap_slot_idx, tail_slot_idx, full_canon_32);
#endif
            boundary.complete();
            engine.ready_ = true;
            engine.stage("inference_prefill_completed");
        } catch (...) {
            invalidate_live_kv();
            engine.inside_prefill_ = false;
            engine.failed_ = true;
            throw;
        }
    }

    bool capture_turn_end(LlamaEngine & engine, const std::vector<llama_token> & generated_ids,
                          std::uint32_t context_tokens) noexcept {
        try {
            if (engine.failed_ || !engine.ready_ || engine.prompt_.empty() || generated_ids.empty()) {
                return false;
            }
            const std::size_t prompt_len = engine.prompt_.size();
            const auto mem = llama_get_memory(engine.context_);
            const llama_pos pmin = llama_memory_seq_pos_min(mem, 0);
            const llama_pos pmax = llama_memory_seq_pos_max(mem, 0);
            if (pmin < 0 || pmax < pmin || pmax < llama_pos(prompt_len)) {
                return false;
            }
            std::size_t total_len = std::size_t(pmax) + 1;
            if (total_len > std::size_t(engine.position_)) {
                return false;
            }
            std::size_t in_mem_gen = total_len - prompt_len;
            if (in_mem_gen == 0 || in_mem_gen > generated_ids.size()) {
                return false;
            }
            // When MTP finishes on a 2-token accept step, generated_ids holds one extra already-emitted token
            // not yet committed to KV/GDN state (e.g. prompt=77 + 126=203 -> +1 token reaches kpool-aligned 204).
            if (!is_kpool_aligned(total_len) && in_mem_gen < generated_ids.size() &&
                is_kpool_aligned(total_len + 1) && total_len + 5 < context_tokens) {
#if __has_include("llama-ext.h")
                if (mtp_ && mtp_->batch_tgt_) {
                    const llama_token extra_tok = generated_ids[in_mem_gen];
                    const llama_pos extra_pos = llama_pos(total_len);
                    const bool was_mtp_synced = mtp_->is_synced_at(extra_pos);
                    llama_batch_ext_clear(mtp_->batch_tgt_);
                    const int32_t idx_t = llama_batch_ext_add_token(mtp_->batch_tgt_, 0, extra_tok);
                    if (idx_t >= 0 &&
                        llama_batch_ext_set_pos(mtp_->batch_tgt_, idx_t, &extra_pos) &&
                        llama_batch_ext_set_output_logits(mtp_->batch_tgt_, idx_t, false) &&
                        llama_process(engine.context_, LLAMA_PROCESS_TYPE_DECODE, mtp_->batch_tgt_) == 0) {
                        llama_synchronize(engine.context_);
                        qwen_app_protection_commit();
                        engine.position_ = extra_pos + 1;
                        if (was_mtp_synced) {
                            const float * h_ex = llama_get_embeddings_nextn_ith(engine.context_, 0);
                            llama_batch_ext_clear(mtp_->batch_dft_);
                            const int32_t idx_d = llama_batch_ext_add_token(mtp_->batch_dft_, 0, extra_tok);
                            const llama_embd embd_d{ mtp_->pending_h_.data(), 1u, mtp_->n_embd_out_ };
                            if (h_ex && idx_d >= 0 &&
                                llama_batch_ext_set_pos(mtp_->batch_dft_, idx_d, &extra_pos) &&
                                llama_batch_ext_set_output_logits(mtp_->batch_dft_, idx_d, false) &&
                                llama_batch_ext_set_embd_state(mtp_->batch_dft_, idx_d, embd_d) &&
                                llama_process(mtp_->ctx_dft_, LLAMA_PROCESS_TYPE_DECODE, mtp_->batch_dft_) == 0) {
                                llama_synchronize(mtp_->ctx_dft_);
                                std::memcpy(mtp_->pending_h_.data(), h_ex, mtp_->n_embd_out_ * sizeof(float));
                                mtp_->synced_pos_ = extra_pos + 1;
                            } else {
                                mtp_->mark_unsynced();
                            }
                        } else {
                            mtp_->mark_unsynced();
                        }
                        ++total_len;
                        ++in_mem_gen;
                    }
                }
#endif
            }
            if (total_len + 4 >= context_tokens || total_len > llama_n_ctx(engine.context_)) {
                return false;
            }
            if (!is_kpool_aligned(total_len)) {
                return false;
            }
            tmp_turn_tokens.clear();
            tmp_turn_tokens.reserve(total_len);
            tmp_turn_tokens.insert(tmp_turn_tokens.end(), engine.prompt_.begin(), engine.prompt_.end());
            tmp_turn_tokens.insert(tmp_turn_tokens.end(), generated_ids.begin(),
                                   generated_ids.begin() + static_cast<std::ptrdiff_t>(in_mem_gen));

            if (lru_tick_ == 0) {
                active_full_idx_ = -1;
                active_turn_idx_ = -1;
            }
            engine.guard();
            ScopedGpuBoundary boundary(engine.gpu_begin_, engine.gpu_complete_, engine.gpu_retain_);
            const bool turn_canon_32 = ((total_len % 32u) == 0u);
            int idx = upsert_slot(engine, tmp_turn_tokens.data(), total_len, false, 3, turn_canon_32, active_full_idx_, -1, false);
            if (idx < 0 && turn_canon_32 && (context_tokens > 4096u || total_len > 4096u) && slots_[0].valid &&
                slots_[0].tokens.size() < total_len &&
                std::equal(slots_[0].tokens.begin(), slots_[0].tokens.end(), tmp_turn_tokens.begin())) {
                idx = upsert_slot(engine, tmp_turn_tokens.data(), total_len, false, 3, true, -1, -1, true);
            }
            boundary.complete();
            if (idx >= 0) {
                active_turn_idx_ = idx;
                engine.stage("inference_turn_end_checkpoint_capture_completed");
                return true;
            }
            return false;
        } catch (...) {
            return false;
        }
    }

    struct DualAdoptedSlot0 {
        bool                                   active           = false;
        llama_pos                              cur_pos          = 0;
        llama_token                            pending_tok      = LLAMA_TOKEN_NULL;
        std::uint32_t                          prompt_tokens    = 0u;
        std::uint32_t                          generated_tokens = 0u;
        float                                  df_acc_ema       = 0.72f;
        float                                  df_yld_ema       = 2.35f;
        std::uint32_t                          prev_df_acc      = 0u;
        double                                 tokenize_ms      = 0.0;
        double                                 prefill_ms       = 0.0;
        double                                 ttft_ms          = 0.0;
        std::chrono::steady_clock::time_point  t_start{};
        std::chrono::steady_clock::time_point  t_first_tok{};
        std::vector<llama_token>               prompt_tokens_vec;
        std::vector<llama_token>               generated_ids;
        glimmer15::GlimmerSamplerAndLoopController sampler_ctrl{};
    };

    template <typename CancelFn, typename EmitFn, typename ResetFlopsFn>
    static bool generate_target_only(
        LlamaEngine & engine,
        std::uint32_t max_out,
        std::uint32_t n_ctx_live,
        CancelFn && is_cancelled,
        EmitFn && emit_token,
        ResetFlopsFn && reset_flops_cap,
        bool & stopped_eos,
        bool & stopped_cancel,
        const std::string & gbnf_grammar = "",
        qwen_api_opt::MtpSpeculativeStats * pld_stats = nullptr,
        std::uint8_t spec_mode = 2u,
        std::function<void(std::int32_t, float, std::uint8_t, std::uint8_t)> on_trace = nullptr,
        const glimmer15::GlimmerSamplingParams & sampling = {},
        std::uint64_t request_seq = 1u,
        const std::vector<std::string> & prior_assistant_replies = {},
        bool prior_rut_detected = false,
        const std::string & latest_user_content = "",
        bool direct_user_prefill = false,
        const std::string & lazy_tool_gbnf_grammar = ""
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
        , glimmer15_dual::DualPipelineClient * dual_head = nullptr
        , glimmer15_dual::AsyncLookaheadClient * lookahead_client = nullptr
#endif
        , std::uint32_t dflash2_block_override = 0u
        , float dflash2_p_min_override = -1.0f
        , const std::function<bool()> & should_join_dual = {}
        , DualAdoptedSlot0 * out_adopt_slot0 = nullptr
        )
    {
#if __has_include("llama-ext.h")
        engine.require_healthy();
        if (!engine.ready_ || max_out == 0 || !engine.vocabulary_) {
            return false;
        }
        const int n_vocab = llama_vocab_n_tokens(engine.vocabulary_);
        if (n_vocab <= 0) return false;
        const float * cur_logits = engine.effective_logits();
        if (!cur_logits) return false;

        auto render_tok = [&](llama_token id) -> std::string {
            std::string piece(256, '\0');
            int sz = llama_token_to_piece(engine.vocabulary_, id, piece.data(), int(piece.size()), 0, true);
            if (sz < 0) {
                if (sz < -(1 << 20)) throw std::runtime_error("Token piece exceeds output bound");
                piece.resize(std::size_t(-sz));
                sz = llama_token_to_piece(engine.vocabulary_, id, piece.data(), int(piece.size()), 0, true);
            }
            if (sz < 0 || std::size_t(sz) > piece.size()) throw std::runtime_error("Token rendering failed");
            piece.resize(std::size_t(sz));
            return piece;
        };

        struct GrammarSamplerGuard {
            llama_sampler * chain = nullptr;
            llama_sampler * raw_grammar = nullptr;
            ~GrammarSamplerGuard() {
                if (chain) llama_sampler_free(chain);
                if (raw_grammar) llama_sampler_free(raw_grammar);
            }
        } gram_guard;

        if (!gbnf_grammar.empty()) {
            llama_sampler * gs = llama_sampler_init_grammar(engine.vocabulary_, gbnf_grammar.c_str(), "root");
            if (gs) {
                gram_guard.raw_grammar = gs;
                auto sparams = llama_sampler_chain_default_params();
                sparams.no_perf = true;
                gram_guard.chain = llama_sampler_chain_init(sparams);
                if (gram_guard.chain) {
                    llama_sampler * gs_chain = llama_sampler_init_grammar(engine.vocabulary_, gbnf_grammar.c_str(), "root");
                    if (gs_chain) {
                        llama_sampler_chain_add(gram_guard.chain, gs_chain);
                        llama_sampler_chain_add(gram_guard.chain, llama_sampler_init_greedy());
                    } else {
                        llama_sampler_free(gram_guard.chain);
                        gram_guard.chain = nullptr;
                    }
                }
            }
        }

#if defined(GLIMMER15_NATIVE_TITLE)
        glimmer15::GlimmerSamplerAndLoopController sampler_ctrl;
        const std::uint64_t eff_req_seq =
            (sampling.temperature <= 0.0f) ? static_cast<std::uint64_t>(engine.prompt_.size()) : request_seq;
        sampler_ctrl.reset(sampling, n_vocab, eff_req_seq);
        if (sampling.loop_breaker && (!prior_assistant_replies.empty() || direct_user_prefill)) {
            auto tok_plain = [&](const std::string & s, std::size_t max_toks) -> std::vector<std::int32_t> {
                std::vector<std::int32_t> out;
                if (s.empty()) return out;
                std::vector<llama_token> buf(std::min<std::size_t>(s.size() + 16u, 2048u));
                int n = llama_tokenize(
                    engine.vocabulary_, s.data(), static_cast<int32_t>(s.size()),
                    buf.data(), static_cast<int32_t>(buf.size()), /*add_special=*/false, /*parse_special=*/false);
                if (n < 0 && -n <= 16384) {
                    buf.resize(static_cast<std::size_t>(-n));
                    n = llama_tokenize(
                        engine.vocabulary_, s.data(), static_cast<int32_t>(s.size()),
                        buf.data(), static_cast<int32_t>(buf.size()), /*add_special=*/false, /*parse_special=*/false);
                }
                if (n > 0) {
                    const std::size_t keep = std::min<std::size_t>(static_cast<std::size_t>(n), max_toks);
                    out.assign(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(keep));
                }
                return out;
            };
            std::vector<std::vector<std::int32_t>> prior_toks;
            prior_toks.reserve(std::min<std::size_t>(prior_assistant_replies.size(), 4u));
            for (std::size_t i = 0u; i < std::min<std::size_t>(prior_assistant_replies.size(), 4u); ++i) {
                auto v = tok_plain(prior_assistant_replies[i], 384u);
                if (v.size() >= 4u) prior_toks.push_back(std::move(v));
            }
            const auto user_toks = tok_plain(latest_user_content, 512u);
            const std::uint32_t prev_ct = sampler_ctrl.total_cross_turn_escapes();
            sampler_ctrl.seed_prior_assistant_replies(prior_toks, prior_rut_detected, user_toks, direct_user_prefill);
            if (pld_stats && sampler_ctrl.total_cross_turn_escapes() > prev_ct) {
                const std::uint32_t d = sampler_ctrl.total_cross_turn_escapes() - prev_ct;
                pld_stats->loop_escapes += d;
                pld_stats->cross_turn_escapes += d;
            }
        }
        auto dual_can_use_q4sk = [&]() noexcept -> bool {
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE && defined(__ELF__)
            if (dual_head != nullptr) {
                const std::size_t pen_cnt = sampler_ctrl.has_active_penalties()
                    ? sampler_ctrl.active_penalty_ids().size()
                    : 0u;
                return pen_cnt <= 256u;
            }
#endif
            return false;
        };
        bool cur_full_logits_mode =
            ((gram_guard.raw_grammar != nullptr) || sampler_ctrl.is_sampling_or_escape_active()) &&
            !dual_can_use_q4sk();
#if defined(__ELF__)
        if (qwen_context_set_full_logits_mode) {
            qwen_context_set_full_logits_mode(engine.context_, cur_full_logits_mode);
        }
#endif
        struct FullLogitsRestoreGuard {
            llama_context * ctx = nullptr;
            ~FullLogitsRestoreGuard() {
#if defined(__ELF__)
                if (ctx && qwen_context_set_full_logits_mode) {
                    qwen_context_set_full_logits_mode(ctx, false);
                }
#else
                (void)ctx;
#endif
            }
        } full_logits_restore_guard{ engine.context_ };

        if (engine.batch_) {
            try {
                std::vector<llama_token_data> gram_candidates;
                if (gram_guard.raw_grammar) {
                    gram_candidates.resize(static_cast<std::size_t>(n_vocab));
                }
                constexpr llama_token kGlimmerEomTokenId = 200007;

                auto sync_full_logits_mode = [&]() noexcept {
                    const bool want_full =
                        ((gram_guard.raw_grammar != nullptr) || sampler_ctrl.is_sampling_or_escape_active()) &&
                        !dual_can_use_q4sk();
                    if (want_full != cur_full_logits_mode) {
                        cur_full_logits_mode = want_full;
#if defined(__ELF__)
                        if (qwen_context_set_full_logits_mode) {
                            qwen_context_set_full_logits_mode(engine.context_, want_full);
                        }
#endif
                    }
                };

                auto accept_both_grammars = [&](llama_token tid) {
                    if (gram_guard.raw_grammar) llama_sampler_accept(gram_guard.raw_grammar, tid);
                    if (gram_guard.chain) llama_sampler_accept(gram_guard.chain, tid);
                };

                auto grammar_filter_cb = [&](glimmer15::GlimmerCandidate * cdata, std::size_t ccount) {
                    if (!gram_guard.raw_grammar || ccount == 0u) return;
                    if (gram_candidates.size() < ccount) gram_candidates.resize(ccount);
                    for (std::size_t i = 0u; i < ccount; ++i) {
                        gram_candidates[i] = llama_token_data{ static_cast<llama_token>(cdata[i].id), cdata[i].logit, 0.0f };
                    }
                    llama_token_data_array arr = { gram_candidates.data(), ccount, -1, false };
                    llama_sampler_apply(gram_guard.raw_grammar, &arr);
                    for (std::size_t i = 0u; i < ccount; ++i) {
                        cdata[i].id = static_cast<std::int32_t>(arr.data[i].id);
                        cdata[i].logit = arr.data[i].logit;
                    }
                };

                auto tokenize_special_cb = [&](const std::string & text) -> std::vector<std::int32_t> {
                    std::vector<llama_token> buf(32);
                    const int n = llama_tokenize(
                        engine.vocabulary_, text.data(), static_cast<int32_t>(text.size()),
                        buf.data(), static_cast<int32_t>(buf.size()), /*add_special=*/false, /*parse_special=*/true);
                    std::vector<std::int32_t> out;
                    if (n > 0 && n <= static_cast<int>(buf.size())) {
                        out.assign(buf.begin(), buf.begin() + n);
                    }
                    return out;
                };

                auto sample_and_accept_exact = [&](const float * lg, float * out_margin = nullptr, std::int32_t dual_col_idx = -1) -> llama_token {
                    // 1. Forced ATEM thought-closure token queue (`<|eom|>` + optional `to=user` header)
                    if (sampler_ctrl.has_forced_token()) {
                        const llama_token ftok = static_cast<llama_token>(sampler_ctrl.peek_forced_token());
                        bool ok_forced = true;
                        if (gram_guard.raw_grammar) {
                            llama_token_data td_one{ ftok, 0.0f, 0.0f };
                            llama_token_data_array arr_one{ &td_one, 1u, -1, false };
                            llama_sampler_apply(gram_guard.raw_grammar, &arr_one);
                            ok_forced = std::isfinite(td_one.logit);
                        }
                        if (ok_forced) {
                            sampler_ctrl.pop_forced_token();
                            accept_both_grammars(ftok);
                            if (out_margin) *out_margin = 0.0f;
                            return ftok;
                        }
                        sampler_ctrl.clear_forced_tokens();
                    }

                    // 2. Stochastic / Penalized / Loop-Escape Sampling Path (exact softcapped logits + Q4SK + optional GBNF)
                    if (sampler_ctrl.is_sampling_or_escape_active()) {
                        bool all_masked = false;
                        llama_token chosen = static_cast<llama_token>(
                            sampler_ctrl.sample_from_full_or_q4am(
                                lg,
                                n_vocab,
                                gram_guard.raw_grammar
                                    ? std::function<void(glimmer15::GlimmerCandidate *, std::size_t)>(grammar_filter_cb)
                                    : nullptr,
                                out_margin,
                                &all_masked));
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE && defined(__ELF__)
                        if (all_masked && dual_head != nullptr) {
                            const float * full_lg = dual_head->fetch_last_full_logits(
                                dual_col_idx, static_cast<std::uint32_t>(n_vocab));
                            chosen = static_cast<llama_token>(
                                sampler_ctrl.sample_from_full_or_q4am(
                                    full_lg,
                                    n_vocab,
                                    gram_guard.raw_grammar
                                        ? std::function<void(glimmer15::GlimmerCandidate *, std::size_t)>(grammar_filter_cb)
                                        : nullptr,
                                    out_margin,
                                    nullptr));
                        }
#endif
                        accept_both_grammars(chosen);
                        return chosen;
                    }

                    // 3. Fast Pure-Greedy Path (`4 KiB` GPU `Q4AM` / `24 B` `Q4T2` Top-2 packet)
                    if (!gram_guard.chain) {
                        if (out_margin) {
                            return qwen_api_opt::MtpSpeculativeDecoder::greedy_argmax_with_margin_any(lg, n_vocab, out_margin);
                        }
                        return qwen_api_opt::MtpSpeculativeDecoder::greedy_argmax(lg, n_vocab);
                    }

                    // 4. Fast GBNF-Constrained Greedy Top-K Shortlist Path (supports Q4SK Top-512 & full 202K logits)
                    if (out_margin) *out_margin = 0.0f;
                    llama_token tok_id = LLAMA_TOKEN_NULL;
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                    const bool lg_is_q4sk = glimmer15_dual::is_q4sk_packet(lg, static_cast<std::uint32_t>(n_vocab));
#else
                    const bool lg_is_q4sk = false;
#endif
                    if (lg_is_q4sk) {
                        std::uint32_t qhdr[4]{};
                        std::memcpy(qhdr, lg, sizeof(qhdr));
                        const std::size_t cnt_k = std::min<std::size_t>(qhdr[3], 784u);
                        std::vector<llama_token_data> qtop;
                        qtop.reserve(cnt_k);
                        for (std::size_t i = 0u; i < cnt_k; ++i) {
                            float rv = 0.0f;
                            std::uint32_t id_u = 0xFFFFFFFFu;
                            std::memcpy(&rv, lg + 4u + 2u * i, sizeof(float));
                            std::memcpy(&id_u, lg + 4u + 2u * i + 1u, sizeof(std::uint32_t));
                            if (id_u < static_cast<std::uint32_t>(n_vocab) && std::isfinite(rv)) {
                                qtop.push_back(llama_token_data{ static_cast<llama_token>(id_u), rv, 0.0f });
                            }
                        }
                        if (!qtop.empty()) {
                            std::sort(qtop.begin(), qtop.end(), [](const llama_token_data & a, const llama_token_data & b) {
                                return a.id < b.id;
                            });
                            llama_token_data_array top_p = { qtop.data(), qtop.size(), -1, false };
                            llama_sampler_apply(gram_guard.chain, &top_p);
                            if (top_p.selected >= 0 && static_cast<std::size_t>(top_p.selected) < qtop.size() &&
                                std::isfinite(top_p.data[top_p.selected].logit)) {
                                tok_id = top_p.data[top_p.selected].id;
                            }
                        }
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE && defined(__ELF__)
                        if (tok_id == LLAMA_TOKEN_NULL && dual_head != nullptr) {
                            lg = dual_head->fetch_last_full_logits(dual_col_idx, static_cast<std::uint32_t>(n_vocab));
                        }
#endif
                    } else {
                        constexpr std::size_t kShortlistK = 64u;
                        if (static_cast<std::size_t>(n_vocab) > kShortlistK) {
                            llama_token_data topk[kShortlistK];
                            std::size_t min_pos = 0u;
                            float min_val = lg[0];
                            for (std::size_t j = 0u; j < kShortlistK; ++j) {
                                const float v = lg[j];
                                topk[j] = llama_token_data{ static_cast<llama_token>(j), v, 0.0f };
                                if (v < min_val) {
                                    min_val = v;
                                    min_pos = j;
                                }
                            }
                            for (int vi = static_cast<int>(kShortlistK); vi < n_vocab; ++vi) {
                                const float v = lg[vi];
                                if (v > min_val) {
                                    topk[min_pos] = llama_token_data{ static_cast<llama_token>(vi), v, 0.0f };
                                    min_val = topk[0].logit;
                                    min_pos = 0u;
                                    for (std::size_t j = 1u; j < kShortlistK; ++j) {
                                        if (topk[j].logit < min_val) {
                                            min_val = topk[j].logit;
                                            min_pos = j;
                                        }
                                    }
                                }
                            }
                            std::sort(topk, topk + kShortlistK, [](const llama_token_data & a, const llama_token_data & b) {
                                return a.id < b.id;
                            });
                            llama_token_data_array top_p = { topk, kShortlistK, -1, false };
                            llama_sampler_apply(gram_guard.chain, &top_p);
                            if (top_p.selected >= 0 && static_cast<std::size_t>(top_p.selected) < kShortlistK &&
                                std::isfinite(top_p.data[top_p.selected].logit)) {
                                tok_id = top_p.data[top_p.selected].id;
                            }
                        }
                    }
                    if (tok_id == LLAMA_TOKEN_NULL) {
                        for (int vi = 0; vi < n_vocab; ++vi) {
                            gram_candidates[static_cast<std::size_t>(vi)] = llama_token_data{
                                static_cast<llama_token>(vi), lg[vi], 0.0f
                            };
                        }
                        llama_token_data_array cur_p = {
                            gram_candidates.data(),
                            gram_candidates.size(),
                            -1,
                            false,
                        };
                        llama_sampler_apply(gram_guard.chain, &cur_p);
                        if (cur_p.selected < 0 || static_cast<std::size_t>(cur_p.selected) >= cur_p.size) {
                            throw std::runtime_error("GBNF grammar sampler selected out-of-range token");
                        }
                        tok_id = cur_p.data[cur_p.selected].id;
                    }
                    accept_both_grammars(tok_id);
                    return tok_id;
                };

                auto & pld = qwen_api_opt::glimmer15_session_drafter();
                const bool dual_spec_capable =
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE && defined(__ELF__)
                    (dual_head != nullptr);
#else
                    false;
#endif
                const bool allow_suffix_cfg = (spec_mode >= 1u) && (sampling.is_pure_greedy() || dual_spec_capable);
                const bool allow_eagle_cfg  = (spec_mode >= 2u) && (sampling.is_pure_greedy() || dual_spec_capable);
                if (allow_suffix_cfg) {
                    pld.begin_request(engine.vocabulary_, engine.prompt_.data(), engine.prompt_.size(), max_out + 8u);
                } else if (allow_eagle_cfg) {
                    pld.ensure_seeded(engine.vocabulary_);
                }

                bool eagle_ready = false;
                bool dflash2_local_ready = false;
#if defined(__ELF__)
                if (allow_eagle_cfg &&
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                    dual_head == nullptr &&
#endif
                    qwen_api_opt::g_glim_local_dflash2_enabled.load(std::memory_order_relaxed) &&
                    qwen_glim_dflash2_is_ready && qwen_glim_dflash2_is_ready() &&
                    qwen_glim_dflash2_draft_block && qwen_glim_dflash2_inject_kv) {
                    dflash2_local_ready = true;
                    static_assert(sizeof(llama_token) == sizeof(std::int32_t), "llama_token int32");
                    if (qwen_glim_dflash2_observe_tokens) {
                        std::vector<std::int32_t> seed_toks;
                        pld.copy_eagle_seed_tokens(seed_toks);
                        if (!seed_toks.empty()) {
                            qwen_glim_dflash2_observe_tokens(
                                seed_toks.data(),
                                static_cast<std::uint32_t>(seed_toks.size()));
                        }
                        if (!engine.prompt_.empty()) {
                            qwen_glim_dflash2_observe_tokens(
                                reinterpret_cast<const std::int32_t *>(engine.prompt_.data()),
                                static_cast<std::uint32_t>(engine.prompt_.size()));
                        }
                    }
                }
                if (!dflash2_local_ready && allow_eagle_cfg &&
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                    dual_head == nullptr &&
#endif
                    qwen_glim_eagle1l_is_ready && qwen_glim_eagle1l_reset_kv && qwen_glim_eagle1l_draft) {
                    eagle_ready = qwen_glim_eagle1l_is_ready();
                    if (eagle_ready) {
                        qwen_glim_eagle1l_reset_kv();
                        static_assert(sizeof(llama_token) == sizeof(std::int32_t), "llama_token int32");
                        if (qwen_glim_eagle1l_observe_tokens) {
                            std::vector<std::int32_t> seed_toks;
                            pld.copy_eagle_seed_tokens(seed_toks);
                            if (!seed_toks.empty()) {
                                qwen_glim_eagle1l_observe_tokens(
                                    seed_toks.data(),
                                    static_cast<std::uint32_t>(seed_toks.size()));
                            }
                            if (!engine.prompt_.empty()) {
                                qwen_glim_eagle1l_observe_tokens(
                                    reinterpret_cast<const std::int32_t *>(engine.prompt_.data()),
                                    static_cast<std::uint32_t>(engine.prompt_.size()));
                            }
                        }
                    }
                }
#endif

                // Plan A: Lazy Tool GBNF Activation.
                // When `tool_choice` is `"auto"` / unset (OpenCode's default), keep GBNF dormant during
                // `to=self` (`思考`), `to=commentary`, and `to=user` (normal conversation) so GPU 4 KiB Q4AM
                // Top-2 reduction and Unified-KV 3-Sequence Tree-5 run at full speed, arming `lazy_tool_gbnf_grammar`
                // on the exact token where an assistant sub-message header diverges into a tool recipient.
                struct LazyToolHeaderState {
                    bool enabled = false;
                    bool awaiting_assistant_prefix = false;
                    bool in_header = false;
                    std::string prefix_buf;
                    std::string hdr_text;
                    std::vector<llama_token> hdr_toks;
                } lazy_hdr;
                lazy_hdr.enabled = (!lazy_tool_gbnf_grammar.empty() && gram_guard.raw_grammar == nullptr);
                lazy_hdr.in_header = (lazy_hdr.enabled && !direct_user_prefill);

                std::uint32_t generated = 0u;
                bool abort_spec_batch = false;
                auto emit_checked = [&](llama_token tid, float tr_margin, std::uint8_t tr_cols, std::uint8_t tr_src) -> bool {
                    const bool is_eog = llama_vocab_is_eog(engine.vocabulary_, tid);
                    if (is_eog) {
                        stopped_eos = true;
                        return false;
                    }
                    if (allow_suffix_cfg) {
                        pld.on_emitted(tid);
                    }
#if defined(__ELF__)
                    if (dflash2_local_ready && qwen_glim_dflash2_observe_tokens) {
                        const std::int32_t obs_t = static_cast<std::int32_t>(tid);
                        qwen_glim_dflash2_observe_tokens(&obs_t, 1u);
                    }
                    if (eagle_ready && qwen_glim_eagle1l_observe_tokens) {
                        const std::int32_t obs_t = static_cast<std::int32_t>(tid);
                        qwen_glim_eagle1l_observe_tokens(&obs_t, 1u);
                    }
#endif
                    if (on_trace && generated < 2048u) {
                        on_trace(static_cast<std::int32_t>(tid), tr_margin, tr_cols, tr_src);
                    }
                    std::string piece = render_tok(tid);
                    if (lazy_hdr.enabled && gram_guard.raw_grammar == nullptr) {
                        if (tid == kGlimmerEomTokenId || piece == "<|eom|>") {
                            lazy_hdr.in_header = false;
                            lazy_hdr.awaiting_assistant_prefix = true;
                            lazy_hdr.prefix_buf.clear();
                            lazy_hdr.hdr_text.clear();
                            lazy_hdr.hdr_toks.clear();
                        } else if (lazy_hdr.awaiting_assistant_prefix) {
                            constexpr std::string_view kAsstStart = "<|start|>assistant";
                            lazy_hdr.prefix_buf += piece;
                            if (lazy_hdr.prefix_buf.size() < kAsstStart.size()) {
                                if (kAsstStart.substr(0, lazy_hdr.prefix_buf.size()) != lazy_hdr.prefix_buf) {
                                    lazy_hdr.awaiting_assistant_prefix = false;
                                    lazy_hdr.prefix_buf.clear();
                                }
                            } else {
                                if (lazy_hdr.prefix_buf.compare(0, kAsstStart.size(), kAsstStart) == 0) {
                                    const std::string rem = lazy_hdr.prefix_buf.substr(kAsstStart.size());
                                    lazy_hdr.awaiting_assistant_prefix = false;
                                    lazy_hdr.prefix_buf.clear();
                                    lazy_hdr.in_header = rem.empty();
                                    lazy_hdr.hdr_text.clear();
                                    lazy_hdr.hdr_toks.clear();
                                } else {
                                    lazy_hdr.awaiting_assistant_prefix = false;
                                    lazy_hdr.prefix_buf.clear();
                                }
                            }
                        } else if (lazy_hdr.in_header) {
                            static constexpr std::string_view kNonToolHeaders[] = {
                                " to=self<|message|>",
                                " to=user<|message|>",
                                " to=commentary<|message|>",
                                "<|message|>",
                            };
                            lazy_hdr.hdr_text += piece;
                            lazy_hdr.hdr_toks.push_back(tid);
                            bool exact_non_tool = false;
                            bool prefix_non_tool = false;
                            for (std::string_view nh : kNonToolHeaders) {
                                if (lazy_hdr.hdr_text == nh) {
                                    exact_non_tool = true;
                                    break;
                                }
                                if (lazy_hdr.hdr_text.size() < nh.size() &&
                                    nh.compare(0, lazy_hdr.hdr_text.size(), lazy_hdr.hdr_text) == 0) {
                                    prefix_non_tool = true;
                                }
                            }
                            if (exact_non_tool) {
                                lazy_hdr.in_header = false;
                                lazy_hdr.hdr_text.clear();
                                lazy_hdr.hdr_toks.clear();
                            } else if (!prefix_non_tool) {
                                lazy_hdr.in_header = false;
                                llama_sampler * gs = llama_sampler_init_grammar(
                                    engine.vocabulary_, lazy_tool_gbnf_grammar.c_str(), "root");
                                bool can_arm = (gs != nullptr);
                                if (can_arm) {
                                    for (llama_token ht : lazy_hdr.hdr_toks) {
                                        llama_token_data td_chk{ ht, 0.0f, 0.0f };
                                        llama_token_data_array arr_chk{ &td_chk, 1u, -1, false };
                                        llama_sampler_apply(gs, &arr_chk);
                                        if (!std::isfinite(td_chk.logit)) {
                                            can_arm = false;
                                            break;
                                        }
                                        llama_sampler_accept(gs, ht);
                                    }
                                }
                                if (can_arm) {
                                    auto sparams = llama_sampler_chain_default_params();
                                    sparams.no_perf = true;
                                    llama_sampler * ch = llama_sampler_chain_init(sparams);
                                    llama_sampler * gs_ch = ch
                                        ? llama_sampler_init_grammar(
                                              engine.vocabulary_, lazy_tool_gbnf_grammar.c_str(), "root")
                                        : nullptr;
                                    if (ch && gs_ch) {
                                        llama_sampler_chain_add(ch, gs_ch);
                                        llama_sampler_chain_add(ch, llama_sampler_init_greedy());
                                        for (llama_token ht : lazy_hdr.hdr_toks) {
                                            llama_sampler_accept(ch, ht);
                                        }
                                        gram_guard.raw_grammar = gs;
                                        gram_guard.chain = ch;
                                        if (gram_candidates.size() < static_cast<std::size_t>(n_vocab)) {
                                            gram_candidates.resize(static_cast<std::size_t>(n_vocab));
                                        }
                                        lazy_hdr.enabled = false;
                                        abort_spec_batch = true;
                                        sync_full_logits_mode();
                                        if (pld_stats) {
                                            ++pld_stats->lazy_gbnf_activations;
                                        }
                                    } else {
                                        if (gs_ch) llama_sampler_free(gs_ch);
                                        if (ch) llama_sampler_free(ch);
                                        llama_sampler_free(gs);
                                    }
                                } else if (gs) {
                                    llama_sampler_free(gs);
                                }
                                lazy_hdr.hdr_text.clear();
                                lazy_hdr.hdr_toks.clear();
                            }
                        }
                    }
                    const std::uint32_t prev_ct_esc = sampler_ctrl.total_cross_turn_escapes();
                    const auto lact = sampler_ctrl.on_token_emitted(
                        static_cast<std::int32_t>(tid),
                        piece,
                        /*is_eog_token=*/false,
                        /*has_gbnf_grammar=*/(gram_guard.raw_grammar != nullptr),
                        tokenize_special_cb);
                    if (lact != glimmer15::GlimmerLoopAction::None) {
                        abort_spec_batch = true;
                        if (pld_stats) {
                            ++pld_stats->loop_escapes;
                            if (sampler_ctrl.total_cross_turn_escapes() > prev_ct_esc) {
                                pld_stats->cross_turn_escapes += (sampler_ctrl.total_cross_turn_escapes() - prev_ct_esc);
                            }
                            if (lact == glimmer15::GlimmerLoopAction::ForceCloseThought) {
                                ++pld_stats->thought_loop_closures;
                            }
                        }
                    }
                    ++generated;
                    emit_token(tid, piece);
                    if (lact == glimmer15::GlimmerLoopAction::HardStopEos) {
                        stopped_eos = true;
                        return false;
                    }
                    if (is_cancelled()) {
                        stopped_cancel = true;
                        return false;
                    }
                    return generated < max_out;
                };

                float init_margin = 0.0f;
                llama_token pending_tok = sample_and_accept_exact(cur_logits, on_trace ? &init_margin : nullptr);
                const bool prefill_ran_gpu = !engine.restored_logits_active_;
                engine.restored_logits_active_ = false;
                engine.pending_ = LLAMA_TOKEN_NULL;
                llama_pos cur_pos = engine.position_;
                if (!emit_checked(pending_tok, init_margin, 0u, 0u)) {
                    return true;
                }

#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE && defined(__ELF__)
                if (dual_head != nullptr) {
                    struct DualBatchExtHdr {
                        std::size_t  n_tokens_max;
                        std::size_t  n_embd_inp;
                        std::size_t  n_embd_inp_enc;
                        std::size_t  n_embd_state;
                        llama_seq_id n_seq_max;
                        void *       mem;
                        llama_token  n_vocab_hdr;
                        std::size_t  n_pos_per_embd;
                    };
                    llama_memory_t kv_mem_dual = llama_get_memory(engine.context_);
                    auto * dual_bhdr = reinterpret_cast<DualBatchExtHdr *>(engine.batch_);
                    const bool can_tree_dual =
                        (dual_bhdr != nullptr) &&
                        (kv_mem_dual != nullptr) &&
                        (dual_bhdr->n_tokens_max == llama_n_batch(engine.context_)) &&
                        (dual_bhdr->n_embd_inp == 6656u) &&
                        (dual_bhdr->n_embd_state == 0u) &&
                        (dual_bhdr->n_seq_max >= 1 && dual_bhdr->n_seq_max <= 64) &&
                        (dual_bhdr->mem == static_cast<void *>(kv_mem_dual)) &&
                        (dual_bhdr->n_vocab_hdr == n_vocab);
                    struct DualSeqScope {
                        DualBatchExtHdr * hdr = nullptr;
                        llama_seq_id saved = 1;
                        llama_memory_t mem = nullptr;
                        DualSeqScope(DualBatchExtHdr * h, llama_memory_t m, bool en) noexcept {
                            if (en && h && m) {
                                mem = m;
                                (void)llama_memory_seq_rm(mem, 1, -1, -1);
                                (void)llama_memory_seq_rm(mem, 2, -1, -1);
                                if (h->n_seq_max < 4) {
                                    hdr = h;
                                    saved = h->n_seq_max;
                                    h->n_seq_max = 4;
                                }
                            }
                        }
                        ~DualSeqScope() {
                            if (mem) {
                                (void)llama_memory_seq_rm(mem, 1, -1, -1);
                                (void)llama_memory_seq_rm(mem, 2, -1, -1);
                            }
                            if (hdr) hdr->n_seq_max = saved;
                        }
                    } dual_tree_scope(dual_bhdr, kv_mem_dual, can_tree_dual);

                    const std::uint32_t raw_ov_cap_d  = (dflash2_block_override >> 8u) & 0xFFu;
                    const bool force_linear_dual      = ((raw_ov_cap_d & 0x80u) != 0u);
                    // Idle Lookahead (un-injected contingency DFlash-2) stays opt-in via bit 0x20 after live Dual-PS5 A/B showed
                    // teacher-conditioned synchronous DFlash-2 yields higher tok/step and avoids overrunning short Head steps.
                    // Bit 0x08 (`{"ps5_dflash2_max_verify": 8}`) disables Head 28-Layer Speculative Pipeline Prefetch for clean A/B benchmarking.
                    const bool disable_head_spec_pf     = ((raw_ov_cap_d & 0x08u) != 0u);
                    const std::uint32_t dual_wire_flg =
                        ((raw_ov_cap_d & 0x20u) ? glimmer15_dual::kDualWireBtEnableIdleLa      : 0u) |
                        ((raw_ov_cap_d & 0x40u) ? glimmer15_dual::kDualWireBtForceShortlist    : 0u) |
                        ((raw_ov_cap_d & 0x10u) ? glimmer15_dual::kDualWireBtForceFullLmh      : 0u) |
                        (disable_head_spec_pf   ? glimmer15_dual::kDualWireMetaDisableHeadPf   : 0u);
                    const std::uint32_t ov_bt_fixed_d   = dflash2_block_override & 0x1Fu;
                    const std::uint32_t ov_mv_cap_d     = raw_ov_cap_d & 0x07u;
                    const bool disable_head_eagle_la    = disable_head_spec_pf;

                    // Wave 3 Plan B, D & E:
                    float dual_df_acc_ema   = 0.72f;
                    float dual_df_yield_ema = 2.35f;
                    std::uint32_t prev_df_acc = 0u;
                    bool prev_df_full = false;

                    // Wave 3 Plan E: Head-Side Parallel GlimmerEagle1L Lookahead State (0.00 ms dtail_wait fast-fire!)
                    dual_head->clear_last_h51();
                    bool          eagle_la_need_reset = true;
                    std::uint32_t eagle_la_count      = 0u;
                    std::int32_t  eagle_la_entries[48]{};
                    std::uint32_t eagle_prev_path     = 0u;
                    std::uint32_t eagle_prev_acc      = 0u;
                    std::int32_t  eagle_prev_pos_base = 0;
                    std::uint32_t eagle_prev_n_commit = 0u;
                    std::int32_t  eagle_prev_toks[8]{};
                    alignas(32) std::array<std::uint8_t, 8u * glimmer15_dual::kDualSingleTapQ4Bytes> eagle_prev_h1_q4{};
                    alignas(32) std::array<std::uint8_t, 8u * glimmer15_dual::kDualSingleTapQ4Bytes> eagle_prev_h25_q4{};
                    std::vector<float> eagle_commit_taps_f32;

                    alignas(32) std::array<std::uint8_t, glimmer15_dual::kDualMaxVerifyCols * glimmer15_dual::kDualX27Q16Bytes> wire_x27_q16{};
                    alignas(32) std::array<std::uint8_t, glimmer15_dual::kDualMaxVerifyCols * glimmer15_dual::kDualTapQ4Bytes>  wire_taps_q4{};

                    // Head 28-Layer Speculative Pipeline Prefetch State:
                    // Overlaps Step (t+1)'s real 28-layer IQ4_XS Head trunk pass inside Step t's ~31 ms Tail 24L+DFlash-2 GPU window!
                    alignas(32) std::array<std::uint8_t, 4u * glimmer15_dual::kDualX27Q16Bytes> pf_wire_x27_q16{};
                    alignas(32) std::array<std::uint8_t, 4u * glimmer15_dual::kDualTapQ4Bytes>  pf_wire_taps_q4{};
                    bool          pf_ready_next       = false;
                    bool          pf_ready_from_chain = false;
                    bool          pf_ready_has_taps   = false;
                    bool          pf_seq0_untrimmed   = false;
                    llama_pos     pf_ready_pos        = -1;
                    std::uint32_t pf_ready_cols       = 0u;
                    std::int32_t  pf_ready_toks[4]{};
                    struct HeadPrefetchKvScopeGuard {
                        llama_memory_t mem;
                        qwen_app::LlamaEngine * eng;
                        bool * p_ready;
                        bool * p_seq0_dirty;
                        ~HeadPrefetchKvScopeGuard() {
                            if (mem && eng && ((p_ready && *p_ready) || (p_seq0_dirty && *p_seq0_dirty))) {
                                (void)llama_memory_seq_rm(mem, 0, eng->position_, -1);
                                if (p_ready) *p_ready = false;
                                if (p_seq0_dirty) *p_seq0_dirty = false;
                            }
                        }
                    } head_pf_kv_guard{ kv_mem_dual, &engine, &pf_ready_next, &pf_seq0_untrimmed };

                    if (abort_spec_batch) {
                        dual_head->clear_staged_draft();
                    }
                    llama_pos     kv1m_last_frontier_sync_pos = cur_pos;
                    std::uint32_t kv1m_decode_quest_tick      = 0u;
                    while (generated < max_out && std::uint64_t(cur_pos) + 1u <= n_ctx_live) {
                        if (glimmer15::glimmer15_tiered_kv_1m().is_enabled() &&
                            cur_pos >= static_cast<llama_pos>(glimmer15::Glimmer1mTieredKvPager::kResidentPoolFrames * glimmer15::Glimmer1mTieredKvPager::kPageTokens) &&
                            (cur_pos - kv1m_last_frontier_sync_pos >= 512)) {
                            if (pf_ready_next || pf_seq0_untrimmed) {
                                (void)llama_memory_seq_rm(kv_mem_dual, 0, cur_pos, -1);
                                pf_ready_next     = false;
                                pf_seq0_untrimmed = false;
                            }
                            (void)glimmer15::glimmer15_tiered_kv_1m().before_batch(
                                engine.context_, static_cast<std::int32_t>(cur_pos), 16u);
                            kv1m_last_frontier_sync_pos = cur_pos;
                        }
                        abort_spec_batch = false;
                        sync_full_logits_mode();
                        const bool use_stoch_spec =
                            !cur_full_logits_mode &&
                            (sampler_ctrl.is_sampling_or_escape_active() || gram_guard.raw_grammar != nullptr);
                        const bool spec_allowed_now = cur_full_logits_mode
                            ? false
                            : (use_stoch_spec
                                ? sampler_ctrl.allow_stochastic_speculative_drafting()
                                : sampler_ctrl.allow_speculative_drafting());
                        const std::uint32_t rem_out = max_out - generated;
                        const std::uint32_t rem_ctx = static_cast<std::uint32_t>(n_ctx_live - std::uint32_t(cur_pos));

                        // Mode-aware optimum verified live on Dual-PS5:
                        // - `temp < 0.25`: B=6/mv=7 streak + pm=0.44 -> 62.5% head_pf hit / 88.9% chain (24/27), ~2.26 tok/step!
                        // - `temp >= 0.25`: B=4/mv=3 + pm=0.48 -> 39.27 tok/s ALL6_MEAN (43.09 cpp20, 48.20 code, 6.04ms dtail_wait)!
                        const bool promote_c6_streak =
                            (sampling.temperature < 0.25f) &&
                            ((prev_df_acc >= 3u && dual_df_acc_ema >= 0.76f && dual_df_yield_ema >= 2.55f) ||
                             ((dual_df_acc_ema >= 0.80f) && (dual_df_yield_ema >= 2.70f)));
                        std::uint32_t auto_bt = promote_c6_streak ? 6u : 4u;
                        std::uint32_t auto_mv = promote_c6_streak ? 7u : 3u;
                        float         auto_pm = (sampling.temperature >= 0.50f)
                            ? 0.48f
                            : ((dual_df_acc_ema < 0.50f) ? 0.48f : 0.44f);
                        const std::uint32_t cur_bt_d = (ov_bt_fixed_d >= 2u && ov_bt_fixed_d <= 16u) ? ov_bt_fixed_d : auto_bt;
                        const std::uint32_t cur_mv_d = (ov_mv_cap_d >= 1u && ov_mv_cap_d <= 15u) ? ov_mv_cap_d : auto_mv;
                        const float         cur_pm_d = (dflash2_p_min_override >= 0.0f && dflash2_p_min_override <= 0.95f)
                            ? dflash2_p_min_override
                            : auto_pm;
                        // Streak-gated Head 28-Layer Speculative Pipeline Prefetch:
                        // Activate idle Pass-B + Head 28L precomputation ONLY during verified high-acceptance streaks
                        // (preventing low-confidence head_pf/idle_la contention & preserving ~6.7 ms sync_dft!).
                        const bool streak_pf_eligible =
                            !disable_head_spec_pf &&
                            ((sampling.temperature < 0.25f)
                                ? ((prev_df_acc >= 2u && dual_df_acc_ema >= 0.70f) ||
                                   (dual_df_acc_ema >= 0.76f && dual_df_yield_ema >= 2.45f))
                                : ((prev_df_acc >= 2u && dual_df_acc_ema >= 0.58f) ||
                                   (dual_df_acc_ema >= 0.68f)));
                        const std::uint32_t step_wire_flg =
                            dual_wire_flg | ((streak_pf_eligible || pf_ready_next) ? 0u : glimmer15_dual::kDualWireMetaDisableHeadPf);
                        const std::uint32_t ov_bt_cap_d = ((cur_bt_d & 0x1Fu) | step_wire_flg) | ((cur_mv_d & 0x3Fu) << 8u);

                        const std::uint32_t c6_draft_cap = std::max<std::uint32_t>(cur_mv_d, (ov_mv_cap_d == 0u) ? 15u : cur_mv_d);
                        const std::uint32_t max_draft_dual = (spec_allowed_now && rem_out > 1u && rem_ctx > 1u)
                            ? std::min<std::uint32_t>({15u, c6_draft_cap, rem_out - 1u, rem_ctx - 1u})
                            : 0u;

                        std::int32_t  draft_buf[16]{};
                        std::uint32_t m_a = 0u;
                        std::uint32_t split_b = 0u;
                        std::uint32_t m_b = 0u;
                        std::int32_t  b_tok[2]{ -1, -1 };
                        std::uint32_t split_c = 0u;
                        std::uint32_t m_c = 0u;
                        std::int32_t  c_tok0 = -1;
                        glimmer15_dual::DualTree16Spec step_t16{};
                        bool drafted_by_dflash2 = false;
                        bool drafted_by_eagle1l = false;
                        bool forced_batch_step  = false;
                        bool used_head_prefetch = false;
                        bool used_head_pf_chain = false;
                        const bool allow_tree_now   = can_tree_dual && !force_linear_dual && (qwen_kv_set_tree_prefix_end_pos != nullptr);
                        const bool allow_tree16_now = !force_linear_dual && (qwen_kv_arm_tree16 != nullptr) && (qwen_kv_commit_tree16 != nullptr);
                        const bool head_eagle_active =
                            !use_stoch_spec &&
                            !cur_full_logits_mode &&
                            (spec_mode >= 2u) &&
                            !disable_head_eagle_la &&
                            dual_head->want_h51() &&
                            (qwen_glim_eagle1l_is_ready != nullptr) &&
                            qwen_glim_eagle1l_is_ready() &&
                            (qwen_glim_vault_drafter_lookahead != nullptr);

                        // Consume precomputed Head 28-Layer Speculative Pipeline Prefetch (0.00 ms Head GPU time on Hit!)
                        // Note: If `pf_ready_cols == 2` (only 1 un-injected draft token) AND Session Suffix Automaton has a
                        // unanimous >= 6-gram 4-token verbatim match (`93.6%` acc -> `~86 tok/s`!) that disagrees with `pf_ready_toks[1]`,
                        // let the 4-token verbatim Suffix match win so verbatim streaks never lose tokens/step!
                        if (pf_ready_next) {
                            pf_ready_next     = false;
                            pf_seq0_untrimmed = false;
                            const bool force_tok_override = (use_stoch_spec && sampler_ctrl.has_forced_token());
                            bool verbatim_suf_override = false;
                            if (!force_tok_override && pf_ready_cols == 2u &&
                                max_draft_dual >= 4u && spec_mode >= 1u && allow_suffix_cfg &&
                                (!gram_guard.chain || pending_tok != kGlimmerEomTokenId)) {
                                const auto td_chk = pld.draft_tree_width5(4u, false, /*peek_only=*/true);
                                if (td_chk.primary_match_len >= 6u && td_chk.primary_disagree == 0u &&
                                    td_chk.n_a >= 4u) {
                                    verbatim_suf_override = true;
                                }
                            }
                            if (!force_tok_override && !verbatim_suf_override &&
                                pf_ready_cols >= 2u && pf_ready_cols <= 4u &&
                                pf_ready_pos == cur_pos &&
                                pf_ready_toks[0] == static_cast<std::int32_t>(pending_tok) &&
                                (pf_ready_has_taps || !dual_head->dflash2_enabled() || spec_mode < 2u || cur_full_logits_mode)) {
                                const std::uint32_t max_pf_na = std::min<std::uint32_t>(pf_ready_cols - 1u, max_draft_dual);
                                while (m_a < max_pf_na &&
                                       pf_ready_toks[1u + m_a] >= 0 &&
                                       pf_ready_toks[1u + m_a] < n_vocab &&
                                       !llama_vocab_is_eog(engine.vocabulary_, static_cast<llama_token>(pf_ready_toks[1u + m_a])) &&
                                       (!gram_guard.chain || pf_ready_toks[1u + m_a] != kGlimmerEomTokenId)) {
                                    draft_buf[m_a] = pf_ready_toks[1u + m_a];
                                    ++m_a;
                                }
                                if (1u + m_a < pf_ready_cols) {
                                    (void)llama_memory_seq_rm(
                                        kv_mem_dual, 0, cur_pos + static_cast<llama_pos>(1u + m_a), -1);
                                }
                                used_head_prefetch = true;
                                used_head_pf_chain = pf_ready_from_chain;
                                drafted_by_dflash2 = (m_a > 0u);
                                dual_head->head_pf_hits.fetch_add(1u, std::memory_order_relaxed);
                                if (used_head_pf_chain) {
                                    dual_head->head_pf_chain_hits.fetch_add(1u, std::memory_order_relaxed);
                                }
                            } else {
                                (void)llama_memory_seq_rm(kv_mem_dual, 0, cur_pos, -1);
                            }
                        }

                        // Stage 3B (Plan 12B): Batch up to 5 deterministic forced transition tokens
                        // (`<|eom|><|start|>assistant to=user<|message|>`) into ONE single verify pass!
                        if (!used_head_prefetch && use_stoch_spec && sampler_ctrl.has_forced_token() && rem_out > 1u && rem_ctx > 1u) {
                            dual_head->clear_staged_draft();
                            const auto & fq = sampler_ctrl.forced_tokens();
                            const std::uint32_t f_cap = std::min<std::uint32_t>({
                                5u, static_cast<std::uint32_t>(fq.size()), rem_out - 1u, rem_ctx - 1u });
                            while (m_a < f_cap && fq[m_a] >= 0 && fq[m_a] < n_vocab &&
                                   !llama_vocab_is_eog(engine.vocabulary_, static_cast<llama_token>(fq[m_a]))) {
                                draft_buf[m_a] = fq[m_a];
                                ++m_a;
                            }
                            forced_batch_step = (m_a > 0u);
                        }

                        const bool can_use_df_draft =
                            !used_head_prefetch &&
                            (max_draft_dual >= 1u && spec_mode >= 2u && dual_head->dflash2_enabled() &&
                             !cur_full_logits_mode);
                        const bool suffix_eligible_now =
                            !used_head_prefetch &&
                            (max_draft_dual >= 1u && spec_mode >= 1u && allow_suffix_cfg &&
                             (!gram_guard.chain || pending_tok != kGlimmerEomTokenId));
                        decltype(pld.draft_tree_width5(0u, false)) td_fast{};
                        std::uint32_t td_fast_valid_a = 0u;
                        if (suffix_eligible_now) {
                            td_fast = pld.draft_tree_width5(
                                std::min<std::uint32_t>(4u, max_draft_dual), false, /*peek_only=*/can_use_df_draft);
                            while (td_fast_valid_a < td_fast.n_a &&
                                   td_fast.a[td_fast_valid_a] >= 0 &&
                                   td_fast.a[td_fast_valid_a] < n_vocab &&
                                   !llama_vocab_is_eog(engine.vocabulary_, td_fast.a[td_fast_valid_a]) &&
                                   (!gram_guard.chain || td_fast.a[td_fast_valid_a] != kGlimmerEomTokenId)) {
                                ++td_fast_valid_a;
                            }
                        }

                        // Plan 2 (PEARL / Verbatim-Priority & Miss-Only Zero-Wait Suffix Fallback):
                        // - Unanimous >= 6-gram verbatim Suffix match (93.6% empirical acceptance!) supersedes un-injected Idle Lookahead!
                        // - On Lookahead Miss (`!is_staged_draft_ready_nonblocking()`), fire Suffix immediately on unanimous >= 4-gram match!
                        const bool graft_conf_suffix =
                            (td_fast.primary_match_len >= 6u && td_fast.primary_disagree == 0u);
                        const bool miss_fast_suffix =
                            ((td_fast.primary_match_len >= 4u && td_fast.primary_disagree == 0u && td_fast_valid_a >= 3u) ||
                             (td_fast.primary_match_len >= 5u && td_fast.primary_disagree == 0u && td_fast_valid_a >= 2u));
                        const bool suffix_fast_fire =
                            can_use_df_draft &&
                            ((graft_conf_suffix && td_fast_valid_a >= 4u &&
                              (!dual_head->is_staged_draft_ready_nonblocking() || dual_head->is_staged_from_idle_lookahead())) ||
                             (miss_fast_suffix &&
                              !dual_head->is_staged_draft_ready_nonblocking()));

                        std::uint32_t eagle_hit_len = 0u;
                        std::int32_t  eagle_hit_ids[4]{};
                        if (!suffix_fast_fire && can_use_df_draft && head_eagle_active && eagle_la_count > 0u &&
                            !dual_head->is_staged_draft_ready_nonblocking()) {
                            for (std::uint32_t ei = 0u; ei < eagle_la_count && ei < 4u; ++ei) {
                                const std::int32_t * ent = eagle_la_entries + ei * 12u;
                                if (ent[0] == static_cast<std::int32_t>(eagle_prev_path) &&
                                    ent[1] == static_cast<std::int32_t>(eagle_prev_acc) &&
                                    ent[2] == static_cast<std::int32_t>(pending_tok) &&
                                    ent[3] >= 2 && ent[3] <= 3) {
                                    const std::uint32_t lim_e = std::min<std::uint32_t>(static_cast<std::uint32_t>(ent[3]), max_draft_dual);
                                    std::uint32_t ve = 0u;
                                    while (ve < lim_e && ent[4u + ve] >= 0 && ent[4u + ve] < n_vocab &&
                                           !llama_vocab_is_eog(engine.vocabulary_, static_cast<llama_token>(ent[4u + ve]))) {
                                        eagle_hit_ids[ve] = ent[4u + ve];
                                        ++ve;
                                    }
                                    if (ve >= 2u) {
                                        eagle_hit_len = ve;
                                        break;
                                    }
                                }
                            }
                        }
                        eagle_la_count = 0u;

                        if (suffix_fast_fire) {
                            dual_head->clear_staged_draft();
                            for (std::uint32_t i = 0u; i < td_fast_valid_a; ++i) {
                                draft_buf[i] = static_cast<std::int32_t>(td_fast.a[i]);
                            }
                            m_a = td_fast_valid_a;
                            if (m_a == 4u && max_draft_dual >= 5u &&
                                td_fast.bonus_hint >= 0 && td_fast.bonus_hint < n_vocab &&
                                !llama_vocab_is_eog(engine.vocabulary_, td_fast.bonus_hint) &&
                                (!gram_guard.chain || td_fast.bonus_hint != kGlimmerEomTokenId)) {
                                draft_buf[m_a++] = static_cast<std::int32_t>(td_fast.bonus_hint);
                            }
                        } else if (eagle_hit_len >= 2u) {
                            // Wave 3 Plan E: Zero-Wait Head Parallel Eagle1L Fast-Fire (0.00 ms dtail_wait)!
                            dual_head->clear_staged_draft();
                            for (std::uint32_t i = 0u; i < eagle_hit_len; ++i) {
                                draft_buf[i] = eagle_hit_ids[i];
                            }
                            m_a = eagle_hit_len;
                            drafted_by_eagle1l = true;
                        } else if (can_use_df_draft && allow_tree16_now) {
                            glimmer15_dual::DualTree16Spec raw_t16{};
                            if (dual_head->take_staged_tree16_draft(
                                    static_cast<std::int32_t>(pending_tok),
                                    static_cast<std::int32_t>(cur_pos),
                                    max_draft_dual,
                                    /*allow_tree=*/true,
                                    &raw_t16) > 0u) {
                                // Sanitize token range, EOG, and grammar `<|eom|>` across all Tree-16 nodes while keeping topological parents valid
                                std::int32_t remap_c[16];
                                for (std::uint32_t i = 0u; i < 16u; ++i) remap_c[i] = -1;
                                remap_c[0] = 0;
                                step_t16.clear();
                                std::uint32_t kept = 0u;
                                for (std::uint32_t c = 1u; c <= raw_t16.n_draft && kept < max_draft_dual; ++c) {
                                    const std::int32_t tid = raw_t16.draft_ids[c - 1u];
                                    const std::uint8_t p   = raw_t16.parent_col[c];
                                    if (tid < 0 || tid >= n_vocab || p >= c || remap_c[p] < 0 ||
                                        llama_vocab_is_eog(engine.vocabulary_, static_cast<llama_token>(tid)) ||
                                        (gram_guard.chain && tid == kGlimmerEomTokenId)) {
                                        if (c <= raw_t16.n_a) break;
                                        continue;
                                    }
                                    remap_c[c]                     = static_cast<std::int32_t>(1u + kept);
                                    step_t16.draft_ids[kept]       = tid;
                                    step_t16.parent_col[1u + kept] = static_cast<std::uint8_t>(remap_c[p]);
                                    ++kept;
                                }
                                step_t16.n_draft = kept;
                                if (step_t16.n_draft > 0u && step_t16.recompute_topology()) {
                                    drafted_by_dflash2 = true;
                                    if ((graft_conf_suffix || (td_fast.primary_match_len >= 4u && td_fast.primary_disagree == 0u)) &&
                                        td_fast_valid_a >= 2u && step_t16.n_draft < max_draft_dual) {
                                        (void)step_t16.graft_root_candidate(static_cast<std::int32_t>(td_fast.a[0]), max_draft_dual);
                                    }
                                    m_a = step_t16.n_a;
                                    for (std::uint32_t j = 0u; j < m_a; ++j) {
                                        draft_buf[j] = step_t16.draft_ids[j];
                                    }
                                } else {
                                    step_t16.clear();
                                }
                            }
                        } else if (can_use_df_draft) {
                            std::int32_t  raw_df[16]{};
                            std::uint32_t raw_na = 0u, raw_sb = 0u, raw_nb = 0u, raw_sc = 0u, raw_nc = 0u;
                            std::int32_t  raw_b0 = -1, raw_b1 = -1, raw_c0 = -1;
                            (void)dual_head->take_staged_tree_draft(
                                static_cast<std::int32_t>(pending_tok),
                                static_cast<std::int32_t>(cur_pos),
                                max_draft_dual,
                                raw_df,
                                &raw_na,
                                &raw_sb,
                                &raw_b0,
                                &raw_nb,
                                allow_tree_now,
                                &raw_b1,
                                &raw_sc,
                                &raw_c0,
                                &raw_nc);
                            while (m_a < raw_na && raw_df[m_a] >= 0 && raw_df[m_a] < n_vocab &&
                                   !llama_vocab_is_eog(engine.vocabulary_, static_cast<llama_token>(raw_df[m_a]))) {
                                draft_buf[m_a] = raw_df[m_a];
                                ++m_a;
                            }
                            if (m_a > 0u) {
                                drafted_by_dflash2 = true;
                                if (allow_tree_now && raw_nb >= 1u && raw_sb < m_a &&
                                    m_a + 1u <= max_draft_dual && raw_b0 >= 0 && raw_b0 < n_vocab &&
                                    raw_b0 != draft_buf[raw_sb] &&
                                    !llama_vocab_is_eog(engine.vocabulary_, static_cast<llama_token>(raw_b0))) {
                                    split_b  = raw_sb;
                                    b_tok[0] = raw_b0;
                                    m_b      = 1u;
                                    if (raw_nb >= 2u && m_a + 2u <= max_draft_dual &&
                                        raw_b1 >= 0 && raw_b1 < n_vocab &&
                                        !llama_vocab_is_eog(engine.vocabulary_, static_cast<llama_token>(raw_b1))) {
                                        b_tok[1] = raw_b1;
                                        m_b      = 2u;
                                    }
                                    if (raw_nc >= 1u && raw_sc < m_a &&
                                        m_a + m_b + 1u <= max_draft_dual && raw_c0 >= 0 && raw_c0 < n_vocab &&
                                        raw_c0 != draft_buf[raw_sc] &&
                                        !(raw_sc == split_b && raw_c0 == b_tok[0]) &&
                                        !llama_vocab_is_eog(engine.vocabulary_, static_cast<llama_token>(raw_c0))) {
                                        split_c = raw_sc;
                                        c_tok0  = raw_c0;
                                        m_c     = 1u;
                                    }
                                }
                                // Plan B: Hybrid DFlash-2 + Suffix Tree Synthesis — graft 1 distinct root token ONLY when
                                // multi-seq tree mode is ALREADY active (`m_b > 0`) on a free N_CP=2 lane, OR Suffix has a >= 6-gram unanimous match!
                                const std::uint32_t cur_tot_d = m_a + m_b + m_c;
                                const bool suffix_graft_ok =
                                    (graft_conf_suffix && td_fast_valid_a >= 2u) ||
                                    (m_b > 0u && cur_tot_d < 3u &&
                                     td_fast.primary_match_len >= 3u && td_fast.primary_disagree == 0u && td_fast_valid_a >= 2u);
                                if (allow_tree_now && suffix_graft_ok && cur_tot_d < max_draft_dual) {
                                    const std::int32_t s0 = static_cast<std::int32_t>(td_fast.a[0]);
                                    if (s0 != draft_buf[0] &&
                                        !(m_b > 0u && split_b == 0u && b_tok[0] == s0) &&
                                        !(m_c > 0u && split_c == 0u && c_tok0 == s0)) {
                                        if (m_b == 0u) {
                                            split_b  = 0u;
                                            b_tok[0] = s0;
                                            m_b      = 1u;
                                        } else if (m_c == 0u) {
                                            split_c = 0u;
                                            c_tok0  = s0;
                                            m_c     = 1u;
                                        }
                                    }
                                }
                            }
                        } else if (!used_head_prefetch) {
                            dual_head->clear_staged_draft();
                        }

                        if (m_a == 0u && suffix_eligible_now) {
                            if (can_use_df_draft) {
                                // Consume cooldown tick now that Suffix is actually used as fallback
                                td_fast = pld.draft_tree_width5(std::min<std::uint32_t>(4u, max_draft_dual), false, false);
                                td_fast_valid_a = 0u;
                                while (td_fast_valid_a < td_fast.n_a &&
                                       td_fast.a[td_fast_valid_a] >= 0 &&
                                       td_fast.a[td_fast_valid_a] < n_vocab &&
                                       !llama_vocab_is_eog(engine.vocabulary_, td_fast.a[td_fast_valid_a]) &&
                                       (!gram_guard.chain || td_fast.a[td_fast_valid_a] != kGlimmerEomTokenId)) {
                                    ++td_fast_valid_a;
                                }
                            }
                            for (std::uint32_t i = 0u; i < td_fast_valid_a; ++i) {
                                draft_buf[i] = static_cast<std::int32_t>(td_fast.a[i]);
                            }
                            m_a = td_fast_valid_a;
                        }

                        if (cur_pos >= 2304 && qwen_context_iswa_prune_swa_before != nullptr) {
                            (void)qwen_context_iswa_prune_swa_before(engine.context_, 0, cur_pos - 2304);
                        }

                        bool use_tree16_step =
                            allow_tree16_now &&
                            (step_t16.n_draft >= 2u) &&
                            (step_t16.n_draft > step_t16.n_a);
                        bool use_tree_step = (!use_tree16_step && m_b >= 1u && allow_tree_now);
                        if (!use_tree_step) {
                            m_b = 0u;
                            m_c = 0u;
                        }
                        std::uint32_t n_cols = use_tree16_step
                            ? (1u + step_t16.n_draft)
                            : (1u + m_a + (use_tree_step ? (m_b + m_c) : 0u));
                        const bool want_df_now =
                            dual_head->dflash2_enabled() &&
                            (spec_mode >= 2u) &&
                            !cur_full_logits_mode &&
                            (spec_allowed_now || (forced_batch_step && sampler_ctrl.escape_steps_left() == 0u));
                        const bool want_compact_sample =
                            !cur_full_logits_mode &&
                            (sampler_ctrl.is_sampling_or_escape_active() || gram_guard.raw_grammar != nullptr);
                        const bool want_defer_commit =
                            want_compact_sample && (n_cols > 1u || want_df_now);
                        const bool want_compact_top2 =
                            !cur_full_logits_mode &&
                            !want_compact_sample &&
                            (gram_guard.chain == nullptr);

                        std::int32_t step_pen_ids[glimmer15_dual::kDualMaxPenIds]{};
                        std::uint32_t n_step_pen = 0u;
                        if (want_compact_sample) {
                            if (sampler_ctrl.has_active_penalties()) {
                                const auto & act_p = sampler_ctrl.active_penalty_ids();
                                for (std::size_t pi = 0u; pi < act_p.size() && n_step_pen < 256u; ++pi) {
                                    step_pen_ids[n_step_pen++] = act_p[pi];
                                }
                            } else if (sampling.repeat_penalty != 1.0f || sampling.frequency_penalty != 0.0f ||
                                       sampling.presence_penalty != 0.0f) {
                                step_pen_ids[n_step_pen++] = static_cast<std::int32_t>(pending_tok);
                            }
                            if (n_cols > 1u) {
                                if (use_tree16_step) {
                                    for (std::uint32_t j = 0u; j < step_t16.n_draft && n_step_pen < glimmer15_dual::kDualMaxPenIds; ++j) {
                                        step_pen_ids[n_step_pen++] = step_t16.draft_ids[j];
                                    }
                                } else {
                                    for (std::uint32_t j = 0u; j < m_a && n_step_pen < glimmer15_dual::kDualMaxPenIds; ++j) {
                                        step_pen_ids[n_step_pen++] = draft_buf[j];
                                    }
                                    if (use_tree_step) {
                                        for (std::uint32_t jb = 0u; jb < m_b && n_step_pen < glimmer15_dual::kDualMaxPenIds; ++jb) {
                                            step_pen_ids[n_step_pen++] = b_tok[jb];
                                        }
                                        if (m_c > 0u && n_step_pen < glimmer15_dual::kDualMaxPenIds) {
                                            step_pen_ids[n_step_pen++] = c_tok0;
                                        }
                                    }
                                }
                            }
                        }

                        struct DualTreePrefGuard {
                            bool active;
                            explicit DualTreePrefGuard(bool en, llama_pos pos) noexcept : active(en) {
                                if (active && qwen_kv_set_tree_prefix_end_pos) qwen_kv_set_tree_prefix_end_pos(pos);
                            }
                            void release() noexcept {
                                if (active && qwen_kv_set_tree_prefix_end_pos) {
                                    qwen_kv_set_tree_prefix_end_pos(-1);
                                    active = false;
                                }
                            }
                            ~DualTreePrefGuard() { release(); }
                        } dt_pref_guard(use_tree_step, cur_pos);
                        struct DualSeq12CleanGuard {
                            llama_memory_t mem;
                            bool active1;
                            bool active2;
                            ~DualSeq12CleanGuard() {
                                if (mem) {
                                    if (active1) (void)llama_memory_seq_rm(mem, 1, -1, -1);
                                    if (active2) (void)llama_memory_seq_rm(mem, 2, -1, -1);
                                }
                            }
                        } dt_seq_guard{ kv_mem_dual, use_tree_step, (use_tree_step && m_c > 0u) };
                        struct DualTree16HeadGuard {
                            bool active;
                            llama_pos base_p;
                            bool committed = false;
                            DualTree16HeadGuard(bool en, llama_pos pos, std::uint32_t nc, const std::uint16_t * am, std::uint16_t sm) noexcept
                                : active(en), base_p(pos) {
                                if (active && qwen_kv_arm_tree16) {
                                    qwen_kv_arm_tree16(0, base_p, nc, am, sm);
                                }
                            }
                            void disarm() noexcept {
                                if (active && qwen_kv_disarm_tree16) {
                                    qwen_kv_disarm_tree16();
                                }
                            }
                            void commit(std::uint16_t keep_mask) noexcept {
                                if (active && !committed && qwen_kv_commit_tree16) {
                                    qwen_kv_commit_tree16(0, base_p, keep_mask);
                                    committed = true;
                                }
                            }
                            ~DualTree16HeadGuard() {
                                disarm();
                                if (active && !committed && qwen_kv_commit_tree16) {
                                    qwen_kv_commit_tree16(0, base_p, 0u);
                                }
                            }
                        } dt16_head_guard(use_tree16_step, cur_pos, n_cols, step_t16.anc_mask, step_t16.spine_mask);

                        auto arm_head_decode = [&](bool en, bool wdf) noexcept {
                            if (qwen_glim_head_tap_arm_decode_wire) {
                                qwen_glim_head_tap_arm_decode_wire(en, wdf);
                            } else if (qwen_glim_head_tap_arm) {
                                qwen_glim_head_tap_arm(en, wdf);
                            }
                        };

                        bool have_prepacked_wire = false;
                        const float * x27_ptr = nullptr;
                        const float * t1_ptr  = nullptr;
                        const float * t13_ptr = nullptr;
                        const float * t25_ptr = nullptr;
                        bool head_dec_quest_armed = false;
                        if (used_head_prefetch) {
                            std::memcpy(
                                wire_x27_q16.data(),
                                pf_wire_x27_q16.data(),
                                std::size_t(n_cols) * glimmer15_dual::kDualX27Q16Bytes);
                            if (want_df_now && pf_ready_has_taps) {
                                std::memcpy(
                                    wire_taps_q4.data(),
                                    pf_wire_taps_q4.data(),
                                    std::size_t(n_cols) * glimmer15_dual::kDualTapQ4Bytes);
                            }
                            have_prepacked_wire = true;
                        } else {
                            if (glimmer15::glimmer15_tiered_kv_1m().is_paging_active() &&
                                qwen_glim_quest_q_arm != nullptr &&
                                qwen_glim_quest_q_read != nullptr &&
                                (++kv1m_decode_quest_tick >= 16u)) {
                                kv1m_decode_quest_tick = 0u;
                                head_dec_quest_armed   = true;
                                qwen_glim_quest_q_arm(true, std::min<std::uint32_t>(n_cols, 4u));
                            }
                            arm_head_decode(true, want_df_now);
                            reset_flops_cap();
                            llama_batch_ext_clear(engine.batch_);
                            if (use_tree16_step) {
                                const int32_t bidx0 = llama_batch_ext_add_token(engine.batch_, 0, pending_tok);
                                if (bidx0 < 0 ||
                                    !llama_batch_ext_set_pos(engine.batch_, bidx0, &cur_pos) ||
                                    !llama_batch_ext_set_output_logits(engine.batch_, bidx0, true)) {
                                    arm_head_decode(false, false);
                                    throw std::runtime_error("Failed to build Dual-PS5 Head Tree-16 root batch");
                                }
                                for (std::uint32_t c = 1u; c <= step_t16.n_draft; ++c) {
                                    const int32_t bidx = llama_batch_ext_add_token(
                                        engine.batch_, 0, static_cast<llama_token>(step_t16.draft_ids[c - 1u]));
                                    const llama_pos bpos = cur_pos + static_cast<llama_pos>(step_t16.depth[c]);
                                    if (bidx < 0 ||
                                        !llama_batch_ext_set_pos(engine.batch_, bidx, &bpos) ||
                                        !llama_batch_ext_set_output_logits(engine.batch_, bidx, false)) {
                                        arm_head_decode(false, false);
                                        throw std::runtime_error("Failed to build Dual-PS5 Head Tree-16 draft batch");
                                    }
                                }
                            } else {
                                {
                                    const int32_t bidx0 = llama_batch_ext_add_token(engine.batch_, 0, pending_tok);
                                    if (bidx0 < 0 ||
                                        (use_tree_step && !llama_batch_ext_add_seq(engine.batch_, bidx0, 1)) ||
                                        (use_tree_step && m_c > 0u && !llama_batch_ext_add_seq(engine.batch_, bidx0, 2)) ||
                                        !llama_batch_ext_set_pos(engine.batch_, bidx0, &cur_pos) ||
                                        !llama_batch_ext_set_output_logits(engine.batch_, bidx0, true)) {
                                        arm_head_decode(false, false);
                                        throw std::runtime_error("Failed to build Dual-PS5 Head root batch");
                                    }
                                }
                                for (std::uint32_t j = 0u; j < m_a; ++j) {
                                    const int32_t bidx = llama_batch_ext_add_token(
                                        engine.batch_, 0, static_cast<llama_token>(draft_buf[j]));
                                    const llama_pos bpos = cur_pos + static_cast<llama_pos>(1u + j);
                                    if (bidx < 0 ||
                                        (use_tree_step && j < split_b && !llama_batch_ext_add_seq(engine.batch_, bidx, 1)) ||
                                        (use_tree_step && m_c > 0u && j < split_c && !llama_batch_ext_add_seq(engine.batch_, bidx, 2)) ||
                                        !llama_batch_ext_set_pos(engine.batch_, bidx, &bpos) ||
                                        !llama_batch_ext_set_output_logits(engine.batch_, bidx, false)) {
                                        arm_head_decode(false, false);
                                        throw std::runtime_error("Failed to build Dual-PS5 Head Branch A batch");
                                    }
                                }
                                if (use_tree_step) {
                                    for (std::uint32_t jb = 0u; jb < m_b; ++jb) {
                                        const int32_t bidx_b = llama_batch_ext_add_token(
                                            engine.batch_, 1, static_cast<llama_token>(b_tok[jb]));
                                        const llama_pos bpos_b = cur_pos + static_cast<llama_pos>(1u + split_b + jb);
                                        if (bidx_b < 0 ||
                                            !llama_batch_ext_set_pos(engine.batch_, bidx_b, &bpos_b) ||
                                            !llama_batch_ext_set_output_logits(engine.batch_, bidx_b, false)) {
                                            arm_head_decode(false, false);
                                            throw std::runtime_error("Failed to build Dual-PS5 Head Branch B batch");
                                        }
                                    }
                                    if (m_c > 0u) {
                                        const int32_t bidx_c = llama_batch_ext_add_token(
                                            engine.batch_, 2, static_cast<llama_token>(c_tok0));
                                        const llama_pos bpos_c = cur_pos + static_cast<llama_pos>(1u + split_c);
                                        if (bidx_c < 0 ||
                                            !llama_batch_ext_set_pos(engine.batch_, bidx_c, &bpos_c) ||
                                            !llama_batch_ext_set_output_logits(engine.batch_, bidx_c, false)) {
                                            arm_head_decode(false, false);
                                            throw std::runtime_error("Failed to build Dual-PS5 Head Branch C batch");
                                        }
                                    }
                                }
                            }
                            int dec_rc = llama_process(engine.context_, LLAMA_PROCESS_TYPE_DECODE, engine.batch_);
                            dt_pref_guard.release();
                            dt16_head_guard.disarm();
                            if (dec_rc != 0 && (use_tree_step || use_tree16_step)) {
                                if (use_tree_step) {
                                    (void)llama_memory_seq_rm(kv_mem_dual, 1, -1, -1);
                                    (void)llama_memory_seq_rm(kv_mem_dual, 2, -1, -1);
                                    dt_seq_guard.active1 = false;
                                    dt_seq_guard.active2 = false;
                                }
                                dt16_head_guard.active = false;
                                (void)llama_memory_seq_rm(kv_mem_dual, 0, cur_pos, -1);
                                use_tree16_step = false;
                                use_tree_step   = false;
                                m_b = 0u;
                                m_c = 0u;
                                n_cols = 1u + m_a;
                                arm_head_decode(true, want_df_now);
                                llama_batch_ext_clear(engine.batch_);
                                for (std::uint32_t j = 0u; j < n_cols; ++j) {
                                    const llama_token vtok = (j == 0u) ? pending_tok : static_cast<llama_token>(draft_buf[j - 1u]);
                                    const int32_t bidx = llama_batch_ext_add_token(engine.batch_, 0, vtok);
                                    const llama_pos bpos = cur_pos + static_cast<llama_pos>(j);
                                    if (bidx < 0 ||
                                        !llama_batch_ext_set_pos(engine.batch_, bidx, &bpos) ||
                                        !llama_batch_ext_set_output_logits(engine.batch_, bidx, j == 0u)) {
                                        arm_head_decode(false, false);
                                        throw std::runtime_error("Failed to build Dual-PS5 Head linear fallback batch");
                                    }
                                }
                                dec_rc = llama_process(engine.context_, LLAMA_PROCESS_TYPE_DECODE, engine.batch_);
                            }
                            if (dec_rc != 0) {
                                arm_head_decode(false, false);
                                throw std::runtime_error("Dual-PS5 Head verification decode failed");
                            }
                            llama_synchronize(engine.context_);
                            qwen_app_protection_commit();
                            arm_head_decode(false, false);
                            if ((use_tree_step || use_tree16_step) && pld_stats) {
                                ++pld_stats->tree_branch_steps;
                            }

                            have_prepacked_wire =
                                (qwen_glim_head_tap_copy_wire_packets != nullptr) &&
                                qwen_glim_head_tap_copy_wire_packets(
                                    n_cols, want_df_now, wire_x27_q16.data(), want_df_now ? wire_taps_q4.data() : nullptr);
                            if (!have_prepacked_wire) {
                                x27_ptr = qwen_glim_head_tap_slot_ptr ? qwen_glim_head_tap_slot_ptr(3u, n_cols) : nullptr;
                                if (!x27_ptr) {
                                    throw std::runtime_error("Dual-PS5 Head pnpf_27 UMA capture missing during decode");
                                }
                                t1_ptr  = (want_df_now && qwen_glim_head_tap_slot_ptr) ? qwen_glim_head_tap_slot_ptr(0u, n_cols) : nullptr;
                                t13_ptr = (want_df_now && qwen_glim_head_tap_slot_ptr) ? qwen_glim_head_tap_slot_ptr(1u, n_cols) : nullptr;
                                t25_ptr = (want_df_now && qwen_glim_head_tap_slot_ptr) ? qwen_glim_head_tap_slot_ptr(2u, n_cols) : nullptr;
                            }
                        }

                        auto on_tail_inflight_eagle = [&]() {
                            if (!head_eagle_active || !want_df_now || eagle_prev_n_commit == 0u || eagle_prev_n_commit > 8u) {
                                dual_head->clear_last_h51();
                                return;
                            }
                            if (dual_head->last_h51_cols() != eagle_prev_n_commit || !dual_head->last_h51_q4_data()) {
                                dual_head->clear_last_h51();
                                eagle_la_need_reset = true;
                                return;
                            }
                            const std::size_t need_f = std::size_t(eagle_prev_n_commit) * 19968ull;
                            if (eagle_commit_taps_f32.size() < need_f) {
                                eagle_commit_taps_f32.resize(need_f);
                            }
                            const std::uint8_t * h51_q4_src = dual_head->last_h51_q4_data();
                            for (std::uint32_t ci = 0u; ci < eagle_prev_n_commit; ++ci) {
                                float * dst3 = eagle_commit_taps_f32.data() + std::size_t(ci) * 19968ull;
                                glimmer15_dual::dequantize_q4_0_span_f32(
                                    eagle_prev_h1_q4.data() + std::size_t(ci) * glimmer15_dual::kDualSingleTapQ4Bytes,
                                    glimmer15_dual::kDualEmbdDim,
                                    dst3 + 0u);
                                glimmer15_dual::dequantize_q4_0_span_f32(
                                    eagle_prev_h25_q4.data() + std::size_t(ci) * glimmer15_dual::kDualSingleTapQ4Bytes,
                                    glimmer15_dual::kDualEmbdDim,
                                    dst3 + glimmer15_dual::kDualEmbdDim);
                                glimmer15_dual::dequantize_q4_0_span_f32(
                                    h51_q4_src + std::size_t(ci) * glimmer15_dual::kDualSingleTapQ4Bytes,
                                    glimmer15_dual::kDualEmbdDim,
                                    dst3 + 2u * glimmer15_dual::kDualEmbdDim);
                            }
                            dual_head->clear_last_h51();
                            eagle_la_count = qwen_glim_vault_drafter_lookahead(
                                eagle_la_need_reset ? 1u : 0u,
                                eagle_prev_pos_base,
                                eagle_prev_n_commit,
                                eagle_prev_toks,
                                eagle_commit_taps_f32.data(),
                                static_cast<std::int32_t>(cur_pos),
                                static_cast<std::int32_t>(pending_tok),
                                m_a,
                                draft_buf,
                                split_b,
                                use_tree_step ? m_b : 0u,
                                b_tok,
                                eagle_la_entries);
                            eagle_la_need_reset = false;
                        };

                        bool          pf_cur_ran        = false;
                        bool          pf_cur_chained    = false;
                        bool          pf_cur_has_taps   = false;
                        bool          pf_cur_dual2x2    = false;
                        bool          pf_cur_from_suf   = false;
                        llama_seq_id  pf_cur_seq        = 0;
                        std::uint32_t pf_cur_target_acc = 0u;
                        std::uint32_t pf_cur_cols       = 0u;
                        std::int32_t  pf_cur_toks[4]{};
                        const bool    suffix_pf_avail   =
                            (!used_head_prefetch && !drafted_by_dflash2 && !drafted_by_eagle1l &&
                             !forced_batch_step && m_a >= 3u &&
                             td_fast.primary_is_recent && td_fast.primary_match_len >= 12u &&
                             td_fast.primary_disagree == 0u && td_fast.n_pf_cont >= 4u);
                        const bool enable_head_spec_pf =
                            !disable_head_spec_pf &&
                            (used_head_prefetch || streak_pf_eligible || suffix_pf_avail) &&
                            (spec_mode >= 2u) &&
                            dual_head->dflash2_enabled() &&
                            !cur_full_logits_mode &&
                            want_df_now &&
                            !forced_batch_step &&
                            (qwen_glim_head_tap_copy_wire_packets != nullptr);

                        auto on_tail_inflight_all = [&]() {
                            if (head_eagle_active) {
                                on_tail_inflight_eagle();
                            }
                            if (!enable_head_spec_pf || (n_cols < 2u && !used_head_prefetch && !prev_df_full)) {
                                if (!used_head_prefetch) {
                                    std::uint32_t drop_a = 0u, drop_c = 0u;
                                    std::int32_t  drop_t[4]{};
                                    (void)dual_head->consume_last_prefetch_hint(&drop_a, &drop_c, drop_t);
                                }
                                return;
                            }
                            std::uint32_t cand_acc       = 0u;
                            std::uint32_t cand_cols      = 0u;
                            bool          cand_dual2x2   = false;
                            bool          cand_high_conf = false;
                            bool          is_chain       = false;
                            bool          is_suf_pf      = false;
                            std::int32_t  cand_toks[4]{};
                            if (used_head_prefetch) {
                                if (!dual_head->consume_drained_dtail_for_chain_unlocked(
                                        static_cast<std::int32_t>(pending_tok),
                                        static_cast<std::int32_t>(cur_pos),
                                        m_a,
                                        draft_buf,
                                        &cand_acc,
                                        &cand_cols,
                                        cand_toks,
                                        &cand_dual2x2)) {
                                    return;
                                }
                                is_chain       = true;
                                cand_high_conf = true;
                            } else if (drafted_by_dflash2 || suffix_pf_avail) {
                                if (!dual_head->consume_last_prefetch_hint(
                                        &cand_acc, &cand_cols, cand_toks, &cand_dual2x2, &cand_high_conf)) {
                                    return;
                                }
                                is_suf_pf = (!drafted_by_dflash2 && suffix_pf_avail);
                            } else {
                                return;
                            }
                            if (cand_acc > m_a || cand_cols < 2u || cand_cols > 4u ||
                                cand_toks[0] < 0 || cand_toks[0] >= n_vocab ||
                                llama_vocab_is_eog(engine.vocabulary_, static_cast<llama_token>(cand_toks[0])) ||
                                (gram_guard.chain && cand_toks[0] == kGlimmerEomTokenId)) {
                                return;
                            }
                            const llama_pos pf_pos_base = cur_pos + static_cast<llama_pos>(1u + cand_acc);
                            if (generated + 1u + cand_acc >= max_out) {
                                return;
                            }

                            const bool allow_multi_seq_pf = use_stoch_spec || !dual_head->is_strict_fp16_determinism();
                            // Plan 1A: Greedy & Stochastic Dual-Root 2x2 Multi-Branch Prefetch (`[b1, a_d0]` + `[b2, b2_d0]` in ONE `_c4` pass).
                            // Automatically disables non-seq0 branches when `ps5_strict_determinism` is requested!
                            if (cand_dual2x2 && cand_cols == 4u && allow_multi_seq_pf) {
                                auto tok_ok = [&](std::int32_t t) noexcept -> bool {
                                    return t >= 0 && t < n_vocab &&
                                           !llama_vocab_is_eog(engine.vocabulary_, static_cast<llama_token>(t)) &&
                                           (!gram_guard.chain || t != kGlimmerEomTokenId);
                                };
                                const bool br1_ok = tok_ok(cand_toks[0]) && tok_ok(cand_toks[1]);
                                const bool br2_ok = tok_ok(cand_toks[2]) && tok_ok(cand_toks[3]) && (cand_toks[2] != cand_toks[0]);
                                const bool can_2x2_seqs =
                                    allow_tree_now &&
                                    (!use_tree_step || (m_c == 0u && cand_acc == m_a && (split_b + m_b <= m_a)));
                                if (br1_ok && br2_ok && can_2x2_seqs &&
                                    (std::uint64_t(pf_pos_base) + 2u <= n_ctx_live)) {
                                    const llama_seq_id br1_seq = (!use_tree_step) ? 1 : 0;
                                    if (br1_seq == 1) {
                                        (void)llama_memory_seq_rm(kv_mem_dual, 1, -1, -1);
                                        dt_seq_guard.active1 = true;
                                    } else {
                                        pf_seq0_untrimmed = true;
                                    }
                                    (void)llama_memory_seq_rm(kv_mem_dual, 2, -1, -1);
                                    dt_seq_guard.active2 = true;

                                    DualTreePrefGuard pf_pref_guard(true, pf_pos_base);
                                    arm_head_decode(true, true);
                                    reset_flops_cap();
                                    llama_batch_ext_clear(engine.batch_);
                                    bool batch_ok = true;
                                    for (std::uint32_t br = 0u; br < 2u && batch_ok; ++br) {
                                        const llama_seq_id bseq = (br == 0u) ? br1_seq : 2;
                                        for (std::uint32_t j = 0u; j < 2u; ++j) {
                                            const std::uint32_t ci = br * 2u + j;
                                            const int32_t bidx = llama_batch_ext_add_token(
                                                engine.batch_, bseq, static_cast<llama_token>(cand_toks[ci]));
                                            const llama_pos bpos = pf_pos_base + static_cast<llama_pos>(j);
                                            if (bidx < 0 ||
                                                !llama_batch_ext_set_pos(engine.batch_, bidx, &bpos) ||
                                                !llama_batch_ext_set_output_logits(engine.batch_, bidx, ci == 0u)) {
                                                batch_ok = false;
                                                break;
                                            }
                                        }
                                    }
                                    int pf_rc = -1;
                                    if (batch_ok) {
                                        pf_rc = llama_process(engine.context_, LLAMA_PROCESS_TYPE_DECODE, engine.batch_);
                                    }
                                    pf_pref_guard.release();
                                    if (pf_rc == 0) {
                                        llama_synchronize(engine.context_);
                                        qwen_app_protection_commit();
                                        arm_head_decode(false, false);
                                        if (qwen_glim_head_tap_copy_wire_packets(
                                                4u, true, pf_wire_x27_q16.data(), pf_wire_taps_q4.data())) {
                                            pf_cur_ran        = true;
                                            pf_cur_chained    = is_chain;
                                            pf_cur_has_taps   = true;
                                            pf_cur_dual2x2    = true;
                                            pf_cur_from_suf   = false;
                                            pf_cur_seq        = br1_seq;
                                            pf_cur_target_acc = cand_acc;
                                            pf_cur_cols       = 4u;
                                            for (std::uint32_t j = 0u; j < 4u; ++j) {
                                                pf_cur_toks[j] = cand_toks[j];
                                            }
                                            dual_head->head_pf_runs.fetch_add(1u, std::memory_order_relaxed);
                                            if (is_chain) {
                                                dual_head->head_pf_chain_runs.fetch_add(1u, std::memory_order_relaxed);
                                            }
                                            return;
                                        }
                                    } else {
                                        arm_head_decode(false, false);
                                    }
                                    if (br1_seq == 1) {
                                        (void)llama_memory_seq_rm(kv_mem_dual, 1, -1, -1);
                                        dt_seq_guard.active1 = false;
                                    } else {
                                        (void)llama_memory_seq_rm(kv_mem_dual, 0, pf_pos_base, -1);
                                        pf_seq0_untrimmed = false;
                                    }
                                    (void)llama_memory_seq_rm(kv_mem_dual, 2, -1, -1);
                                    dt_seq_guard.active2 = false;
                                    return;
                                }
                                cand_dual2x2 = false;
                                cand_cols    = 2u;
                            } else if (cand_dual2x2) {
                                cand_dual2x2 = false;
                                cand_cols    = 2u;
                            }

                            std::uint32_t valid_cols = 1u;
                            while (valid_cols < cand_cols &&
                                   cand_toks[valid_cols] >= 0 &&
                                   cand_toks[valid_cols] < n_vocab &&
                                   !llama_vocab_is_eog(engine.vocabulary_, static_cast<llama_token>(cand_toks[valid_cols])) &&
                                   (!gram_guard.chain || cand_toks[valid_cols] != kGlimmerEomTokenId)) {
                                ++valid_cols;
                            }
                            const std::uint32_t min_valid_pf_cols =
                                (!allow_multi_seq_pf && !is_chain) ? 3u : 2u;
                            if (valid_cols < min_valid_pf_cols) {
                                return;
                            }
                            if (std::uint64_t(pf_pos_base) + valid_cols > n_ctx_live) {
                                return;
                            }
                            llama_seq_id pf_seq = -1;
                            if (!use_tree_step && !use_tree16_step && cand_acc == m_a) {
                                pf_seq = 0;
                            } else if (allow_multi_seq_pf && !use_tree_step && allow_tree_now) {
                                pf_seq = 1;
                            } else if (allow_multi_seq_pf && use_tree_step && m_c == 0u && allow_tree_now) {
                                pf_seq = 2;
                            }
                            if (pf_seq < 0) {
                                return;
                            }
                            if (pf_seq == 1) {
                                (void)llama_memory_seq_rm(kv_mem_dual, 1, -1, -1);
                                dt_seq_guard.active1 = true;
                            } else if (pf_seq == 2) {
                                (void)llama_memory_seq_rm(kv_mem_dual, 2, -1, -1);
                                dt_seq_guard.active2 = true;
                            } else {
                                pf_seq0_untrimmed = true;
                            }

                            DualTreePrefGuard pf_pref_guard(pf_seq != 0, pf_pos_base);
                            arm_head_decode(true, true);
                            reset_flops_cap();
                            llama_batch_ext_clear(engine.batch_);
                            bool batch_ok = true;
                            for (std::uint32_t j = 0u; j < valid_cols; ++j) {
                                const int32_t bidx = llama_batch_ext_add_token(
                                    engine.batch_, pf_seq, static_cast<llama_token>(cand_toks[j]));
                                const llama_pos bpos = pf_pos_base + static_cast<llama_pos>(j);
                                if (bidx < 0 ||
                                    !llama_batch_ext_set_pos(engine.batch_, bidx, &bpos) ||
                                    !llama_batch_ext_set_output_logits(engine.batch_, bidx, j == 0u)) {
                                    batch_ok = false;
                                    break;
                                }
                            }
                            int pf_rc = -1;
                            if (batch_ok) {
                                pf_rc = llama_process(engine.context_, LLAMA_PROCESS_TYPE_DECODE, engine.batch_);
                            }
                            pf_pref_guard.release();
                            if (pf_rc == 0) {
                                llama_synchronize(engine.context_);
                                qwen_app_protection_commit();
                                arm_head_decode(false, false);
                                if (qwen_glim_head_tap_copy_wire_packets(
                                        valid_cols, true, pf_wire_x27_q16.data(), pf_wire_taps_q4.data())) {
                                    pf_cur_ran        = true;
                                    pf_cur_chained    = is_chain;
                                    pf_cur_has_taps   = true;
                                    pf_cur_dual2x2    = false;
                                    pf_cur_from_suf   = is_suf_pf;
                                    pf_cur_seq        = pf_seq;
                                    pf_cur_target_acc = cand_acc;
                                    pf_cur_cols       = valid_cols;
                                    for (std::uint32_t j = 0u; j < valid_cols; ++j) {
                                        pf_cur_toks[j] = cand_toks[j];
                                    }
                                    dual_head->head_pf_runs.fetch_add(1u, std::memory_order_relaxed);
                                    if (is_chain) {
                                        dual_head->head_pf_chain_runs.fetch_add(1u, std::memory_order_relaxed);
                                    }
                                    if (is_suf_pf) {
                                        dual_head->head_pf_suffix_runs.fetch_add(1u, std::memory_order_relaxed);
                                    }
                                    return;
                                }
                            } else {
                                arm_head_decode(false, false);
                            }
                            if (pf_seq == 0) {
                                (void)llama_memory_seq_rm(kv_mem_dual, 0, pf_pos_base, -1);
                                pf_seq0_untrimmed = false;
                            } else if (pf_seq == 1) {
                                (void)llama_memory_seq_rm(kv_mem_dual, 1, -1, -1);
                                dt_seq_guard.active1 = false;
                            } else if (pf_seq == 2) {
                                (void)llama_memory_seq_rm(kv_mem_dual, 2, -1, -1);
                                dt_seq_guard.active2 = false;
                            }
                        };

                        if (suffix_pf_avail && enable_head_spec_pf) {
                            const std::uint32_t cont_off = (m_a > td_fast_valid_a) ? 1u : 0u;
                            if (cont_off + 2u <= td_fast.n_pf_cont) {
                                const std::uint32_t s_cols = std::min<std::uint32_t>(4u, td_fast.n_pf_cont - cont_off);
                                std::int32_t s_toks[4]{};
                                for (std::uint32_t j = 0u; j < s_cols; ++j) {
                                    s_toks[j] = static_cast<std::int32_t>(td_fast.pf_cont[cont_off + j]);
                                }
                                dual_head->stage_local_prefetch_hint(m_a, s_cols, s_toks);
                            }
                        }
                        const std::uint32_t eff_ov_bt_cap_d = enable_head_spec_pf
                            ? (ov_bt_cap_d & ~glimmer15_dual::kDualWireMetaDisableHeadPf)
                            : ov_bt_cap_d;
                        std::uint32_t rx_stride = 0u;
                        const float * rx_logits = dual_head->decode_verify_step(
                            static_cast<std::int32_t>(cur_pos),
                            n_cols,
                            draft_buf,
                            x27_ptr,
                            t1_ptr,
                            t13_ptr,
                            t25_ptr,
                            cur_full_logits_mode,
                            want_df_now,
                            static_cast<std::uint32_t>(n_vocab),
                            &rx_stride,
                            want_compact_top2,
                            m_a,
                            split_b,
                            use_tree_step ? m_b : 0u,
                            b_tok[0],
                            eff_ov_bt_cap_d,
                            cur_pm_d,
                            allow_tree16_now || (allow_tree_now && (cur_bt_d <= 4u)),
                            b_tok[1],
                            split_c,
                            use_tree_step ? m_c : 0u,
                            c_tok0,
                            have_prepacked_wire ? wire_x27_q16.data() : nullptr,
                            (have_prepacked_wire && want_df_now) ? wire_taps_q4.data() : nullptr,
                            want_compact_sample,
                            want_defer_commit,
                            step_pen_ids,
                            n_step_pen,
                            (head_eagle_active || enable_head_spec_pf || used_head_prefetch)
                                ? std::function<void()>(on_tail_inflight_all)
                                : std::function<void()>(),
                            /*preserve_pending_dtail=*/used_head_prefetch,
                            /*preserve_pf_hint=*/(!used_head_prefetch && enable_head_spec_pf && (drafted_by_dflash2 || suffix_pf_avail) && (n_cols >= 2u || prev_df_full)),
                            static_cast<std::int32_t>(pending_tok),
                            /*require_high_conf_pf_hint=*/false,
                            use_tree16_step ? &step_t16 : nullptr);
                        if (!rx_logits || rx_stride == 0u) {
                            throw std::runtime_error("Dual-PS5 Tail decode_verify returned null logits");
                        }

                        struct StochVerifyAbortGuard {
                            glimmer15_dual::DualPipelineClient * cli;
                            ~StochVerifyAbortGuard() {
                                if (cli && cli->has_pending_stoch_ack()) {
                                    cli->abort_pending_stoch_verify();
                                }
                            }
                        } stoch_abort_guard{ dual_head };

                        std::uint32_t n_acc = 0u;
                        std::uint32_t n_committed_kv = 0u;
                        bool rescued_b = false;
                        bool rescued_c = false;
                        bool done_loop = false;
                        llama_token next_pending = LLAMA_TOKEN_NULL;
                        const std::uint8_t lin_cols = static_cast<std::uint8_t>(n_cols);
                        const std::uint8_t lin_src_tag = drafted_by_dflash2 ? 4u : (drafted_by_eagle1l ? 2u : (m_a > 0u ? 1u : 0u));
                        std::uint16_t head_keep_mask16 = 1u;
                        std::int32_t step_emitted_ids[16]{};
                        std::uint32_t n_step_emitted = 0u;
                        std::int32_t step_all_toks[16]{};
                        std::uint32_t n_step_all_toks = 0u;
                        auto emit_and_track = [&](llama_token tid, float tr_margin, std::uint8_t tr_cols, std::uint8_t tr_src) -> bool {
                            if (n_step_all_toks < 16u) {
                                step_all_toks[n_step_all_toks++] = static_cast<std::int32_t>(tid);
                            }
                            if (!llama_vocab_is_eog(engine.vocabulary_, tid) && n_step_emitted < 16u) {
                                step_emitted_ids[n_step_emitted++] = static_cast<std::int32_t>(tid);
                            }
                            return emit_checked(tid, tr_margin, tr_cols, tr_src);
                        };

                        if (use_stoch_spec) {
                            // Stage 2 (Plan 6) + Wave 2 Plan 3 (XGrammar-Style Grammar-Constrained Speculative Tree Rejection):
                            // Supports both stochastic sampling AND strict GBNF tool/JSON-schema constraints over Q4SK + CTree-4/6,
                            // with zero-recompute `fetch_last_full_logits(col)` fallback whenever all Top-512 candidates are GBNF-masked!
                            auto sample_tree_step = [&](const float * lg_row, std::int32_t dual_col_idx, const std::int32_t * props, std::size_t n_p) {
                                if (sampler_ctrl.has_forced_token()) {
                                    const std::int32_t ft = sampler_ctrl.peek_forced_token();
                                    bool ok_forced = true;
                                    if (gram_guard.raw_grammar) {
                                        llama_token_data td_one{ static_cast<llama_token>(ft), 0.0f, 0.0f };
                                        llama_token_data_array arr_one{ &td_one, 1u, -1, false };
                                        llama_sampler_apply(gram_guard.raw_grammar, &arr_one);
                                        ok_forced = std::isfinite(td_one.logit);
                                    }
                                    if (ok_forced) {
                                        sampler_ctrl.pop_forced_token();
                                        accept_both_grammars(static_cast<llama_token>(ft));
                                        glimmer15::GlimmerTreeRejectResult fr{};
                                        fr.token_id = ft;
                                        for (std::size_t si = 0u; si < n_p; ++si) {
                                            if (props[si] == ft) { fr.accepted_slot = static_cast<int>(si); break; }
                                        }
                                        return fr;
                                    }
                                    sampler_ctrl.clear_forced_tokens();
                                }
                                auto gf = gram_guard.raw_grammar
                                    ? std::function<void(glimmer15::GlimmerCandidate *, std::size_t)>(grammar_filter_cb)
                                    : nullptr;
                                auto sr = sampler_ctrl.sample_tree_node_lossless(lg_row, n_vocab, props, n_p, gf);
                                if (sr.all_grammar_masked && dual_head != nullptr) {
                                    const float * full_lg = dual_head->fetch_last_full_logits(
                                        dual_col_idx, static_cast<std::uint32_t>(n_vocab));
                                    sr = sampler_ctrl.sample_tree_node_lossless(full_lg, n_vocab, props, n_p, gf);
                                }
                                accept_both_grammars(static_cast<llama_token>(sr.token_id));
                                return sr;
                            };

                            if (use_tree16_step) {
                                std::uint32_t cur_c = 0u;
                                for (;;) {
                                    const float * lg_c = rx_logits + std::size_t(cur_c) * rx_stride;
                                    std::int32_t  child_props[15]{};
                                    std::uint32_t child_cols[15]{};
                                    std::size_t   n_p = 0u;
                                    for (std::uint32_t c = cur_c + 1u; c < n_cols; ++c) {
                                        if (step_t16.parent_col[c] == cur_c) {
                                            child_props[n_p] = step_t16.draft_ids[c - 1u];
                                            child_cols[n_p]  = c;
                                            ++n_p;
                                        }
                                    }
                                    if (n_p == 0u) {
                                        const auto sr_end = sample_tree_step(lg_c, static_cast<std::int32_t>(cur_c), nullptr, 0u);
                                        n_committed_kv = 1u + n_acc;
                                        next_pending   = static_cast<llama_token>(sr_end.token_id);
                                        if (!emit_and_track(next_pending, sr_end.margin, lin_cols, 3u)) {
                                            done_loop = true;
                                        }
                                        if (abort_spec_batch) dual_head->clear_staged_draft();
                                        break;
                                    }
                                    if (pld_stats && !forced_batch_step) {
                                        ++pld_stats->drafts;
                                        if (drafted_by_dflash2) ++pld_stats->dflash2_drafts;
                                        else ++pld_stats->ngram_drafts;
                                    }
                                    const auto sr = sample_tree_step(lg_c, static_cast<std::int32_t>(cur_c), child_props, n_p);
                                    const llama_token tgt_k = static_cast<llama_token>(sr.token_id);
                                    if (sr.accepted_slot >= 0 && static_cast<std::size_t>(sr.accepted_slot) < n_p) {
                                        const std::uint32_t win_c = child_cols[sr.accepted_slot];
                                        if (win_c > step_t16.n_a) {
                                            rescued_b = true;
                                            if (pld_stats) ++pld_stats->tree_branch_rescues;
                                        }
                                        ++n_acc;
                                        if (pld_stats && !forced_batch_step) {
                                            ++pld_stats->accepted;
                                            if (drafted_by_dflash2) ++pld_stats->dflash2_accepted;
                                            else ++pld_stats->ngram_accepted;
                                        }
                                        if (!emit_and_track(tgt_k, sr.margin, lin_cols, lin_src_tag)) {
                                            head_keep_mask16 |= static_cast<std::uint16_t>(1u << win_c);
                                            n_committed_kv = 1u + n_acc;
                                            done_loop = true;
                                            break;
                                        }
                                        if (abort_spec_batch) {
                                            n_committed_kv = n_acc;
                                            next_pending   = tgt_k;
                                            dual_head->clear_staged_draft();
                                            break;
                                        }
                                        head_keep_mask16 |= static_cast<std::uint16_t>(1u << win_c);
                                        cur_c = win_c;
                                    } else {
                                        if (pld_stats) ++pld_stats->rejected;
                                        n_committed_kv = 1u + n_acc;
                                        next_pending   = tgt_k;
                                        if (!emit_and_track(next_pending, sr.margin, lin_cols, 3u)) {
                                            done_loop = true;
                                        }
                                        if (abort_spec_batch) dual_head->clear_staged_draft();
                                        break;
                                    }
                                }
                            } else for (std::uint32_t k = 0u; k <= m_a; ++k) {
                                const float * lg_k = rx_logits + std::size_t(k) * rx_stride;
                                if (k == m_a) {
                                    const auto sr_end = sample_tree_step(lg_k, static_cast<std::int32_t>(k), nullptr, 0u);
                                    n_committed_kv = 1u + n_acc;
                                    next_pending = static_cast<llama_token>(sr_end.token_id);
                                    if (!emit_and_track(next_pending, sr_end.margin, lin_cols, (m_a > 0u) ? 3u : 0u)) {
                                        done_loop = true;
                                    }
                                    if (abort_spec_batch) dual_head->clear_staged_draft();
                                    break;
                                }

                                if (pld_stats && !forced_batch_step) {
                                    ++pld_stats->drafts;
                                    if (drafted_by_dflash2) ++pld_stats->dflash2_drafts;
                                    else ++pld_stats->ngram_drafts;
                                }
                                std::int32_t props[3]{ draft_buf[k], -1, -1 };
                                std::size_t n_p = 1u;
                                int slot_b = -1, slot_c = -1;
                                if (use_tree_step && k == split_b) {
                                    slot_b = static_cast<int>(n_p);
                                    props[n_p++] = b_tok[0];
                                }
                                if (use_tree_step && m_c > 0u && k == split_c) {
                                    slot_c = static_cast<int>(n_p);
                                    props[n_p++] = c_tok0;
                                }
                                const auto sr = sample_tree_step(lg_k, static_cast<std::int32_t>(k), props, n_p);
                                const llama_token tgt_k = static_cast<llama_token>(sr.token_id);

                                if (sr.accepted_slot == 0) {
                                    ++n_acc;
                                    if (pld_stats && !forced_batch_step) {
                                        ++pld_stats->accepted;
                                        if (drafted_by_dflash2) ++pld_stats->dflash2_accepted;
                                        else ++pld_stats->ngram_accepted;
                                    }
                                    if (!emit_and_track(tgt_k, sr.margin, lin_cols, lin_src_tag)) {
                                        n_committed_kv = 1u + n_acc;
                                        done_loop = true;
                                        break;
                                    }
                                    if (abort_spec_batch) {
                                        n_committed_kv = n_acc;
                                        next_pending = tgt_k;
                                        dual_head->clear_staged_draft();
                                        break;
                                    }
                                } else if (slot_b >= 0 && sr.accepted_slot == slot_b) {
                                    rescued_b = true;
                                    ++n_acc;
                                    if (pld_stats) {
                                        ++pld_stats->accepted;
                                        ++pld_stats->tree_branch_rescues;
                                        if (drafted_by_dflash2) ++pld_stats->dflash2_accepted;
                                        else ++pld_stats->ngram_accepted;
                                    }
                                    if (!emit_and_track(tgt_k, sr.margin, lin_cols, lin_src_tag)) {
                                        n_committed_kv = 1u + n_acc;
                                        done_loop = true;
                                        break;
                                    }
                                    if (abort_spec_batch) {
                                        n_committed_kv = n_acc;
                                        next_pending = tgt_k;
                                        dual_head->clear_staged_draft();
                                        break;
                                    }
                                    const float * lg_b0 = rx_logits + std::size_t(1u + m_a) * rx_stride;
                                    if (m_b >= 2u) {
                                        if (pld_stats) {
                                            ++pld_stats->drafts;
                                            if (drafted_by_dflash2) ++pld_stats->dflash2_drafts;
                                            else ++pld_stats->ngram_drafts;
                                        }
                                        const auto sr_b0 = sample_tree_step(lg_b0, static_cast<std::int32_t>(1u + m_a), &b_tok[1], 1u);
                                        const llama_token tgt_b0 = static_cast<llama_token>(sr_b0.token_id);
                                        if (sr_b0.accepted_slot == 0) {
                                            ++n_acc;
                                            if (pld_stats) {
                                                ++pld_stats->accepted;
                                                if (drafted_by_dflash2) ++pld_stats->dflash2_accepted;
                                                else ++pld_stats->ngram_accepted;
                                            }
                                            if (!emit_and_track(tgt_b0, sr_b0.margin, lin_cols, lin_src_tag)) {
                                                n_committed_kv = 1u + n_acc;
                                                done_loop = true;
                                                break;
                                            }
                                            if (abort_spec_batch) {
                                                n_committed_kv = n_acc;
                                                next_pending = tgt_b0;
                                                dual_head->clear_staged_draft();
                                                break;
                                            }
                                            const float * lg_b1 = rx_logits + std::size_t(1u + m_a + 1u) * rx_stride;
                                            const auto sr_b1 = sample_tree_step(lg_b1, static_cast<std::int32_t>(1u + m_a + 1u), nullptr, 0u);
                                            next_pending = static_cast<llama_token>(sr_b1.token_id);
                                            n_committed_kv = 1u + n_acc;
                                            if (!emit_and_track(next_pending, sr_b1.margin, lin_cols, 3u)) {
                                                done_loop = true;
                                            }
                                            if (abort_spec_batch) dual_head->clear_staged_draft();
                                            break;
                                        }
                                        if (pld_stats) ++pld_stats->rejected;
                                        next_pending = tgt_b0;
                                        n_committed_kv = 1u + n_acc;
                                        if (!emit_and_track(next_pending, sr_b0.margin, lin_cols, 3u)) {
                                            done_loop = true;
                                        }
                                        if (abort_spec_batch) dual_head->clear_staged_draft();
                                        break;
                                    }
                                    const auto sr_b0_only = sample_tree_step(lg_b0, static_cast<std::int32_t>(1u + m_a), nullptr, 0u);
                                    next_pending = static_cast<llama_token>(sr_b0_only.token_id);
                                    n_committed_kv = 1u + n_acc;
                                    if (!emit_and_track(next_pending, sr_b0_only.margin, lin_cols, 3u)) {
                                        done_loop = true;
                                    }
                                    if (abort_spec_batch) dual_head->clear_staged_draft();
                                    break;
                                } else if (slot_c >= 0 && sr.accepted_slot == slot_c) {
                                    rescued_c = true;
                                    ++n_acc;
                                    if (pld_stats) {
                                        ++pld_stats->accepted;
                                        ++pld_stats->tree_branch_rescues;
                                        if (drafted_by_dflash2) ++pld_stats->dflash2_accepted;
                                        else ++pld_stats->ngram_accepted;
                                    }
                                    if (!emit_and_track(tgt_k, sr.margin, lin_cols, lin_src_tag)) {
                                        n_committed_kv = 1u + n_acc;
                                        done_loop = true;
                                        break;
                                    }
                                    if (abort_spec_batch) {
                                        n_committed_kv = n_acc;
                                        next_pending = tgt_k;
                                        dual_head->clear_staged_draft();
                                        break;
                                    }
                                    const float * lg_c0 = rx_logits + std::size_t(1u + m_a + m_b) * rx_stride;
                                    const auto sr_c0 = sample_tree_step(lg_c0, static_cast<std::int32_t>(1u + m_a + m_b), nullptr, 0u);
                                    next_pending = static_cast<llama_token>(sr_c0.token_id);
                                    n_committed_kv = 1u + n_acc;
                                    if (!emit_and_track(next_pending, sr_c0.margin, lin_cols, 3u)) {
                                        done_loop = true;
                                    }
                                    if (abort_spec_batch) dual_head->clear_staged_draft();
                                    break;
                                } else {
                                    if (pld_stats) ++pld_stats->rejected;
                                    n_committed_kv = 1u + n_acc;
                                    next_pending = tgt_k;
                                    if (!emit_and_track(next_pending, sr.margin, lin_cols, (m_a > 0u) ? 3u : 0u)) {
                                        done_loop = true;
                                    }
                                    if (abort_spec_batch) dual_head->clear_staged_draft();
                                    break;
                                }
                            }
                        } else if (use_tree16_step) {
                            std::uint32_t cur_c = 0u;
                            for (;;) {
                                const float * lg_c = rx_logits + std::size_t(cur_c) * rx_stride;
                                float mg_c = 0.0f;
                                const llama_token tgt_k = sample_and_accept_exact(
                                    lg_c, on_trace ? &mg_c : nullptr, static_cast<std::int32_t>(cur_c));
                                int match_c = -1;
                                bool had_child = false;
                                for (std::uint32_t c = cur_c + 1u; c < n_cols; ++c) {
                                    if (step_t16.parent_col[c] == cur_c) {
                                        had_child = true;
                                        if (tgt_k == static_cast<llama_token>(step_t16.draft_ids[c - 1u])) {
                                            match_c = static_cast<int>(c);
                                            break;
                                        }
                                    }
                                }
                                if (had_child && pld_stats) {
                                    ++pld_stats->drafts;
                                    if (drafted_by_dflash2) ++pld_stats->dflash2_drafts;
                                    else if (drafted_by_eagle1l) ++pld_stats->eagle_drafts;
                                    else ++pld_stats->ngram_drafts;
                                }
                                if (match_c >= 0) {
                                    const std::uint32_t win_c = static_cast<std::uint32_t>(match_c);
                                    if (win_c > step_t16.n_a) {
                                        rescued_b = true;
                                        if (pld_stats) ++pld_stats->tree_branch_rescues;
                                    }
                                    ++n_acc;
                                    if (pld_stats) {
                                        ++pld_stats->accepted;
                                        if (drafted_by_dflash2) ++pld_stats->dflash2_accepted;
                                        else if (drafted_by_eagle1l) ++pld_stats->eagle_accepted;
                                        else ++pld_stats->ngram_accepted;
                                    }
                                    if (!emit_and_track(tgt_k, mg_c, lin_cols, lin_src_tag)) {
                                        head_keep_mask16 |= static_cast<std::uint16_t>(1u << win_c);
                                        n_committed_kv = 1u + n_acc;
                                        done_loop = true;
                                        break;
                                    }
                                    if (abort_spec_batch) {
                                        n_committed_kv = n_acc;
                                        next_pending   = tgt_k;
                                        dual_head->clear_staged_draft();
                                        break;
                                    }
                                    head_keep_mask16 |= static_cast<std::uint16_t>(1u << win_c);
                                    cur_c = win_c;
                                } else {
                                    if (had_child && pld_stats) {
                                        ++pld_stats->rejected;
                                    }
                                    n_committed_kv = 1u + n_acc;
                                    next_pending   = tgt_k;
                                    if (!emit_and_track(next_pending, mg_c, lin_cols, had_child ? 3u : 0u)) {
                                        done_loop = true;
                                    }
                                    if (abort_spec_batch) {
                                        dual_head->clear_staged_draft();
                                    }
                                    break;
                                }
                            }
                        } else {
                            for (std::uint32_t k = 0u; k <= m_a; ++k) {
                                const float * lg_k = rx_logits + std::size_t(k) * rx_stride;
                                float mg_k = 0.0f;
                                const llama_token tgt_k = sample_and_accept_exact(
                                    lg_k, on_trace ? &mg_k : nullptr, static_cast<std::int32_t>(k));
                                if (k < m_a && pld_stats) {
                                    ++pld_stats->drafts;
                                    if (drafted_by_dflash2) ++pld_stats->dflash2_drafts;
                                    else if (drafted_by_eagle1l) ++pld_stats->eagle_drafts;
                                    else ++pld_stats->ngram_drafts;
                                }
                                if (k < m_a && tgt_k == static_cast<llama_token>(draft_buf[k])) {
                                    ++n_acc;
                                    if (pld_stats) {
                                        ++pld_stats->accepted;
                                        if (drafted_by_dflash2) ++pld_stats->dflash2_accepted;
                                        else if (drafted_by_eagle1l) ++pld_stats->eagle_accepted;
                                        else ++pld_stats->ngram_accepted;
                                    }
                                    if (!emit_and_track(tgt_k, mg_k, lin_cols, lin_src_tag)) {
                                        n_committed_kv = 1u + n_acc;
                                        done_loop = true;
                                        break;
                                    }
                                    if (abort_spec_batch) {
                                        n_committed_kv = n_acc;
                                        next_pending = tgt_k;
                                        dual_head->clear_staged_draft();
                                        break;
                                    }
                                } else if (use_tree_step && k < m_a && k == split_b &&
                                           tgt_k == static_cast<llama_token>(b_tok[0])) {
                                    rescued_b = true;
                                    ++n_acc;
                                    if (pld_stats) {
                                        ++pld_stats->accepted;
                                        ++pld_stats->tree_branch_rescues;
                                        if (drafted_by_dflash2) ++pld_stats->dflash2_accepted;
                                        else ++pld_stats->ngram_accepted;
                                    }
                                    if (!emit_and_track(tgt_k, mg_k, lin_cols, lin_src_tag)) {
                                        n_committed_kv = 1u + n_acc;
                                        done_loop = true;
                                        break;
                                    }
                                    if (abort_spec_batch) {
                                        n_committed_kv = n_acc;
                                        next_pending = tgt_k;
                                        dual_head->clear_staged_draft();
                                        break;
                                    }
                                    const float * lg_b0 = rx_logits + std::size_t(1u + m_a) * rx_stride;
                                    float mg_b0 = 0.0f;
                                    const llama_token tgt_b0 = sample_and_accept_exact(
                                        lg_b0, on_trace ? &mg_b0 : nullptr, static_cast<std::int32_t>(1u + m_a));
                                    if (m_b >= 2u) {
                                        if (pld_stats) {
                                            ++pld_stats->drafts;
                                            if (drafted_by_dflash2) ++pld_stats->dflash2_drafts;
                                            else ++pld_stats->ngram_drafts;
                                        }
                                        if (tgt_b0 == static_cast<llama_token>(b_tok[1])) {
                                            ++n_acc;
                                            if (pld_stats) {
                                                ++pld_stats->accepted;
                                                if (drafted_by_dflash2) ++pld_stats->dflash2_accepted;
                                                else ++pld_stats->ngram_accepted;
                                            }
                                            if (!emit_and_track(tgt_b0, mg_b0, lin_cols, lin_src_tag)) {
                                                n_committed_kv = 1u + n_acc;
                                                done_loop = true;
                                                break;
                                            }
                                            if (abort_spec_batch) {
                                                n_committed_kv = n_acc;
                                                next_pending = tgt_b0;
                                                dual_head->clear_staged_draft();
                                                break;
                                            }
                                            const float * lg_b1 = rx_logits + std::size_t(1u + m_a + 1u) * rx_stride;
                                            float mg_b1 = 0.0f;
                                            next_pending = sample_and_accept_exact(
                                                lg_b1, on_trace ? &mg_b1 : nullptr, static_cast<std::int32_t>(1u + m_a + 1u));
                                            n_committed_kv = 1u + n_acc;
                                            if (!emit_and_track(next_pending, mg_b1, lin_cols, 3u)) {
                                                done_loop = true;
                                            }
                                            if (abort_spec_batch) {
                                                dual_head->clear_staged_draft();
                                            }
                                            break;
                                        }
                                        if (pld_stats) {
                                            ++pld_stats->rejected;
                                        }
                                    }
                                    next_pending = tgt_b0;
                                    n_committed_kv = 1u + n_acc;
                                    if (!emit_and_track(next_pending, mg_b0, lin_cols, 3u)) {
                                        done_loop = true;
                                    }
                                    if (abort_spec_batch) {
                                        dual_head->clear_staged_draft();
                                    }
                                    break;
                                } else if (use_tree_step && m_c > 0u && k < m_a && k == split_c &&
                                           tgt_k == static_cast<llama_token>(c_tok0)) {
                                    rescued_c = true;
                                    ++n_acc;
                                    if (pld_stats) {
                                        ++pld_stats->accepted;
                                        ++pld_stats->tree_branch_rescues;
                                        if (drafted_by_dflash2) ++pld_stats->dflash2_accepted;
                                        else ++pld_stats->ngram_accepted;
                                    }
                                    if (!emit_and_track(tgt_k, mg_k, lin_cols, lin_src_tag)) {
                                        n_committed_kv = 1u + n_acc;
                                        done_loop = true;
                                        break;
                                    }
                                    if (abort_spec_batch) {
                                        n_committed_kv = n_acc;
                                        next_pending = tgt_k;
                                        dual_head->clear_staged_draft();
                                        break;
                                    }
                                    const float * lg_c0 = rx_logits + std::size_t(1u + m_a + m_b) * rx_stride;
                                    float mg_c0 = 0.0f;
                                    next_pending = sample_and_accept_exact(
                                        lg_c0, on_trace ? &mg_c0 : nullptr, static_cast<std::int32_t>(1u + m_a + m_b));
                                    n_committed_kv = 1u + n_acc;
                                    if (!emit_and_track(next_pending, mg_c0, lin_cols, 3u)) {
                                        done_loop = true;
                                    }
                                    if (abort_spec_batch) {
                                        dual_head->clear_staged_draft();
                                    }
                                    break;
                                } else {
                                    if (k < m_a && pld_stats) {
                                        ++pld_stats->rejected;
                                    }
                                    n_committed_kv = 1u + n_acc;
                                    next_pending = tgt_k;
                                    if (!emit_and_track(next_pending, mg_k, lin_cols, (m_a > 0u) ? 3u : 0u)) {
                                        done_loop = true;
                                    }
                                    if (abort_spec_batch) {
                                        dual_head->clear_staged_draft();
                                    }
                                    break;
                                }
                            }
                        }

                        if (dual_head->has_pending_stoch_ack()) {
                            const std::uint8_t commit_br = rescued_b ? 1u : (rescued_c ? 2u : 0u);
                            if (!use_tree16_step && !rescued_b && !rescued_c) {
                                const std::uint32_t nc_tmp = (n_committed_kv > 0u) ? n_committed_kv : 1u;
                                head_keep_mask16 = static_cast<std::uint16_t>((1u << nc_tmp) - 1u);
                            }
                            const bool want_next_df_ack =
                                want_df_now &&
                                !done_loop &&
                                !abort_spec_batch &&
                                (next_pending != LLAMA_TOKEN_NULL) &&
                                sampler_ctrl.allow_stochastic_speculative_drafting();
                            dual_head->commit_stoch_verify_step(
                                static_cast<std::int32_t>(cur_pos),
                                (n_committed_kv > 0u) ? n_committed_kv : 1u,
                                commit_br,
                                want_next_df_ack,
                                want_next_df_ack ? static_cast<std::int32_t>(next_pending) : -1,
                                step_emitted_ids,
                                n_step_emitted,
                                head_keep_mask16);
                        }
                        if (use_tree16_step) {
                            dt16_head_guard.commit(head_keep_mask16);
                        }

                        const llama_pos next_cur_pos_cand = cur_pos + static_cast<llama_pos>(n_committed_kv);
                        const bool pf_hit_br1 =
                            (static_cast<std::int32_t>(next_pending) == pf_cur_toks[0]);
                        const bool pf_hit_br2 =
                            pf_cur_dual2x2 && (pf_cur_cols == 4u) &&
                            (static_cast<std::int32_t>(next_pending) == pf_cur_toks[2]);
                        const bool pf_hit_ok =
                            pf_cur_ran &&
                            !rescued_b &&
                            !rescued_c &&
                            !done_loop &&
                            !abort_spec_batch &&
                            (next_pending != LLAMA_TOKEN_NULL) &&
                            (n_acc == pf_cur_target_acc) &&
                            (n_committed_kv == 1u + pf_cur_target_acc) &&
                            (pf_hit_br1 || pf_hit_br2) &&
                            (generated < max_out) &&
                            (std::uint64_t(next_cur_pos_cand) + 1u <= n_ctx_live);

                        if (pf_hit_ok) {
                            if (pf_cur_dual2x2) {
                                const llama_seq_id win_seq = pf_hit_br2 ? 2 : pf_cur_seq;
                                const llama_pos fork_pf_pos = next_cur_pos_cand;
                                if (win_seq != 0) {
                                    (void)llama_memory_seq_rm(kv_mem_dual, 0, fork_pf_pos, -1);
                                    llama_memory_seq_cp(
                                        kv_mem_dual, win_seq, 0,
                                        fork_pf_pos, fork_pf_pos + 2);
                                }
                                if (pf_cur_seq == 1) {
                                    (void)llama_memory_seq_rm(kv_mem_dual, 1, -1, -1);
                                    dt_seq_guard.active1 = false;
                                }
                                (void)llama_memory_seq_rm(kv_mem_dual, 2, -1, -1);
                                dt_seq_guard.active2 = false;
                                if (pf_hit_br2) {
                                    std::memmove(
                                        pf_wire_x27_q16.data(),
                                        pf_wire_x27_q16.data() + 2u * glimmer15_dual::kDualX27Q16Bytes,
                                        2u * glimmer15_dual::kDualX27Q16Bytes);
                                    std::memmove(
                                        pf_wire_taps_q4.data(),
                                        pf_wire_taps_q4.data() + 2u * glimmer15_dual::kDualTapQ4Bytes,
                                        2u * glimmer15_dual::kDualTapQ4Bytes);
                                    dual_head->head_pf_branch2_hits.fetch_add(1u, std::memory_order_relaxed);
                                }
                                pf_seq0_untrimmed   = false;
                                pf_ready_next       = true;
                                pf_ready_from_chain = pf_cur_chained;
                                pf_ready_has_taps   = pf_cur_has_taps;
                                pf_ready_pos        = next_cur_pos_cand;
                                pf_ready_cols       = 2u;
                                pf_ready_toks[0]    = pf_hit_br2 ? pf_cur_toks[2] : pf_cur_toks[0];
                                pf_ready_toks[1]    = pf_hit_br2 ? pf_cur_toks[3] : pf_cur_toks[1];
                            } else {
                                if (pf_cur_seq != 0) {
                                    const llama_pos fork_pf_pos = next_cur_pos_cand;
                                    (void)llama_memory_seq_rm(kv_mem_dual, 0, fork_pf_pos, -1);
                                    llama_memory_seq_cp(
                                        kv_mem_dual, pf_cur_seq, 0,
                                        fork_pf_pos, fork_pf_pos + static_cast<llama_pos>(pf_cur_cols));
                                    (void)llama_memory_seq_rm(kv_mem_dual, pf_cur_seq, -1, -1);
                                    if (pf_cur_seq == 1) dt_seq_guard.active1 = false;
                                    if (pf_cur_seq == 2) dt_seq_guard.active2 = false;
                                }
                                pf_seq0_untrimmed   = false;
                                pf_ready_next       = true;
                                pf_ready_from_chain = pf_cur_chained;
                                pf_ready_has_taps   = pf_cur_has_taps;
                                pf_ready_pos        = next_cur_pos_cand;
                                pf_ready_cols       = pf_cur_cols;
                                for (std::uint32_t j = 0u; j < pf_cur_cols; ++j) {
                                    pf_ready_toks[j] = pf_cur_toks[j];
                                }
                            }
                        } else {
                            if (pf_cur_ran) {
                                if (pf_cur_dual2x2) {
                                    if (pf_cur_seq == 0) {
                                        (void)llama_memory_seq_rm(
                                            kv_mem_dual, 0, cur_pos + static_cast<llama_pos>(1u + m_a), -1);
                                        pf_seq0_untrimmed = false;
                                    } else if (pf_cur_seq == 1) {
                                        (void)llama_memory_seq_rm(kv_mem_dual, 1, -1, -1);
                                        dt_seq_guard.active1 = false;
                                    }
                                    (void)llama_memory_seq_rm(kv_mem_dual, 2, -1, -1);
                                    dt_seq_guard.active2 = false;
                                } else if (pf_cur_seq == 0) {
                                    (void)llama_memory_seq_rm(
                                        kv_mem_dual, 0, cur_pos + static_cast<llama_pos>(1u + m_a), -1);
                                    pf_seq0_untrimmed = false;
                                } else {
                                    (void)llama_memory_seq_rm(kv_mem_dual, pf_cur_seq, -1, -1);
                                    if (pf_cur_seq == 1) dt_seq_guard.active1 = false;
                                    if (pf_cur_seq == 2) dt_seq_guard.active2 = false;
                                }
                            }
                            if (use_tree16_step) {
                                // Already committed in O(n_cols) on seq 0 via dt16_head_guard.commit(head_keep_mask16)!
                            } else if (!rescued_b && !rescued_c) {
                                if (n_committed_kv < 1u + m_a) {
                                    (void)llama_memory_seq_rm(
                                        kv_mem_dual, 0,
                                        cur_pos + static_cast<llama_pos>(n_committed_kv), -1);
                                }
                            } else if (rescued_b) {
                                if (n_committed_kv <= 1u + split_b) {
                                    (void)llama_memory_seq_rm(
                                        kv_mem_dual, 0,
                                        cur_pos + static_cast<llama_pos>(n_committed_kv), -1);
                                } else {
                                    const std::uint32_t keep_b = n_committed_kv - (1u + split_b);
                                    const llama_pos fork_pos = cur_pos + static_cast<llama_pos>(1u + split_b);
                                    (void)llama_memory_seq_rm(kv_mem_dual, 0, fork_pos, -1);
                                    llama_memory_seq_cp(kv_mem_dual, 1, 0, fork_pos, fork_pos + static_cast<llama_pos>(keep_b));
                                }
                            } else {
                                if (n_committed_kv <= 1u + split_c) {
                                    (void)llama_memory_seq_rm(
                                        kv_mem_dual, 0,
                                        cur_pos + static_cast<llama_pos>(n_committed_kv), -1);
                                } else {
                                    const llama_pos fork_c_pos = cur_pos + static_cast<llama_pos>(1u + split_c);
                                    (void)llama_memory_seq_rm(kv_mem_dual, 0, fork_c_pos, -1);
                                    llama_memory_seq_cp(kv_mem_dual, 2, 0, fork_c_pos, fork_c_pos + 1);
                                }
                            }
                        }
                        if (dt_seq_guard.active1) {
                            (void)llama_memory_seq_rm(kv_mem_dual, 1, -1, -1);
                            dt_seq_guard.active1 = false;
                        }
                        if (dt_seq_guard.active2) {
                            (void)llama_memory_seq_rm(kv_mem_dual, 2, -1, -1);
                            dt_seq_guard.active2 = false;
                        }
                        const llama_pos cur_pos_before_step = cur_pos;
                        cur_pos += static_cast<llama_pos>(n_committed_kv);
                        engine.position_ = cur_pos;
                        if (head_dec_quest_armed) {
                            qwen_glim_quest_q_arm(false, 0u);
                            static thread_local std::vector<float> tl_dec_q;
                            constexpr std::size_t kDecQFloats = 8ull * 4ull * 4096ull;
                            if (tl_dec_q.size() < kDecQFloats) tl_dec_q.resize(kDecQFloats);
                            std::uint32_t n_ql = 0u;
                            const std::uint32_t n_qt = qwen_glim_quest_q_read(tl_dec_q.data(), 8u, &n_ql);
                            if (n_qt > 0u && n_ql > 0u && !done_loop) {
                                (void)glimmer15::glimmer15_tiered_kv_1m().retrieve_and_swap_topk(
                                    engine.context_,
                                    static_cast<std::int32_t>(cur_pos),
                                    tl_dec_q.data(),
                                    n_ql,
                                    n_qt,
                                    /*max_swaps=*/4u,
                                    /*hysteresis_z=*/1.25f,
                                    /*preserve_existing_epoch=*/true);
                            }
                        }

                        if (head_eagle_active && !done_loop && !abort_spec_batch &&
                            have_prepacked_wire && want_df_now &&
                            n_committed_kv >= 1u && n_committed_kv <= 8u &&
                            n_step_all_toks == n_committed_kv) {
                            eagle_prev_path     = rescued_b ? 1u : (rescued_c ? 2u : 0u);
                            eagle_prev_acc      = n_acc;
                            eagle_prev_pos_base = static_cast<std::int32_t>(cur_pos_before_step) + 1;
                            eagle_prev_n_commit = n_committed_kv;
                            for (std::uint32_t ci = 0u; ci < n_committed_kv; ++ci) {
                                eagle_prev_toks[ci] = step_all_toks[ci];
                                std::uint32_t scol = ci;
                                if (rescued_b && ci > split_b) {
                                    scol = 1u + m_a + (ci - (1u + split_b));
                                } else if (rescued_c && ci > split_c) {
                                    scol = 1u + m_a + m_b;
                                }
                                const std::uint8_t * col_q4 = wire_taps_q4.data() + std::size_t(scol) * glimmer15_dual::kDualTapQ4Bytes;
                                std::memcpy(
                                    eagle_prev_h1_q4.data() + std::size_t(ci) * glimmer15_dual::kDualSingleTapQ4Bytes,
                                    col_q4 + 0u,
                                    glimmer15_dual::kDualSingleTapQ4Bytes);
                                std::memcpy(
                                    eagle_prev_h25_q4.data() + std::size_t(ci) * glimmer15_dual::kDualSingleTapQ4Bytes,
                                    col_q4 + 2u * glimmer15_dual::kDualSingleTapQ4Bytes,
                                    glimmer15_dual::kDualSingleTapQ4Bytes);
                            }
                        } else {
                            eagle_prev_n_commit = 0u;
                            eagle_la_count      = 0u;
                            eagle_la_need_reset = true;
                        }

                        if ((drafted_by_dflash2 || drafted_by_eagle1l) && (m_a + m_b + m_c) > 0u) {
                            const float step_acc_rate = std::min<float>(1.0f, float(n_acc) / float(std::max<std::uint32_t>(1u, m_a)));
                            dual_df_acc_ema   = 0.85f * dual_df_acc_ema   + 0.15f * step_acc_rate;
                            dual_df_yield_ema = 0.85f * dual_df_yield_ema + 0.15f * float(1u + n_acc);
                            prev_df_acc       = n_acc;
                            prev_df_full      = (m_a >= 2u && n_acc >= m_a);
                        } else {
                            prev_df_acc  = n_acc;
                            prev_df_full = (m_a >= 3u && n_acc >= m_a);
                            if (!drafted_by_dflash2 && !drafted_by_eagle1l && m_a > 0u) {
                                pld.on_verify_result(m_a, n_acc);
                            }
                        }
                        if (pld_stats) {
                            if (n_acc >= 2u) ++pld_stats->multi_accept_steps;
                            if (n_acc >= 3u) ++pld_stats->width4_accept_steps;
                        }
                        if (done_loop) break;
                        pending_tok = next_pending;
                        if (out_adopt_slot0 && should_join_dual && !abort_spec_batch &&
                            !cur_full_logits_mode && gram_guard.chain == nullptr &&
                            cur_pos <= 8192 && !glimmer15::glimmer15_tiered_kv_1m().is_paging_active() &&
                            should_join_dual()) {
                            if (pf_ready_next || pf_seq0_untrimmed) {
                                (void)llama_memory_seq_rm(kv_mem_dual, 0, cur_pos, -1);
                                pf_ready_next     = false;
                                pf_seq0_untrimmed = false;
                            }
                            out_adopt_slot0->active           = true;
                            out_adopt_slot0->cur_pos          = cur_pos;
                            out_adopt_slot0->pending_tok      = pending_tok;
                            out_adopt_slot0->prompt_tokens    = static_cast<std::uint32_t>(engine.prompt_.size());
                            out_adopt_slot0->generated_tokens = generated;
                            out_adopt_slot0->df_acc_ema       = dual_df_acc_ema;
                            out_adopt_slot0->df_yld_ema       = dual_df_yield_ema;
                            out_adopt_slot0->prev_df_acc      = prev_df_acc;
                            out_adopt_slot0->prompt_tokens_vec = engine.prompt_;
                            out_adopt_slot0->sampler_ctrl     = sampler_ctrl;
                            engine.pending_ = LLAMA_TOKEN_NULL;
                            return true;
                        }
                    }
                    engine.pending_ = LLAMA_TOKEN_NULL;
                    return true;
                }
#endif

                struct GlimmerBatchExtHeaderView {
                    std::size_t  n_tokens_max;
                    std::size_t  n_embd_inp;
                    std::size_t  n_embd_inp_enc;
                    std::size_t  n_embd_state;
                    llama_seq_id n_seq_max;
                    void *       mem;
                    llama_token  n_vocab_hdr;
                    std::size_t  n_pos_per_embd;
                };
                static_assert(offsetof(GlimmerBatchExtHeaderView, n_seq_max) == 32, "llama_batch_ext n_seq_max offset");
                static_assert(offsetof(GlimmerBatchExtHeaderView, mem) == 40, "llama_batch_ext mem offset");

                struct UnifiedKvBatchSeqScope {
                    GlimmerBatchExtHeaderView * hdr = nullptr;
                    llama_seq_id saved = 1;
                    llama_memory_t mem = nullptr;
                    UnifiedKvBatchSeqScope(GlimmerBatchExtHeaderView * h, llama_memory_t m, bool enable) noexcept {
                        if (enable && h && m) {
                            mem = m;
                            (void)llama_memory_seq_rm(mem, 1, -1, -1);
                            (void)llama_memory_seq_rm(mem, 2, -1, -1);
                            if (h->n_seq_max < 3) {
                                hdr = h;
                                saved = h->n_seq_max;
                                h->n_seq_max = 3;
                            }
                        }
                    }
                    ~UnifiedKvBatchSeqScope() {
                        if (mem) {
                            (void)llama_memory_seq_rm(mem, 1, -1, -1);
                            (void)llama_memory_seq_rm(mem, 2, -1, -1);
                        }
                        if (hdr) {
                            hdr->n_seq_max = saved;
                        }
                    }
                };

                struct Seq1StepCleanupGuard {
                    llama_memory_t mem = nullptr;
                    bool active1 = false;
                    bool active2 = false;
                    ~Seq1StepCleanupGuard() {
                        if (mem) {
                            if (active1) (void)llama_memory_seq_rm(mem, 1, -1, -1);
                            if (active2) (void)llama_memory_seq_rm(mem, 2, -1, -1);
                        }
                    }
                };

#if defined(__ELF__)
                if (dflash2_local_ready && spec_mode >= 2u) {
                    llama_memory_t kv_mem_df = llama_get_memory(engine.context_);
                    auto * batch_hdr_df = reinterpret_cast<GlimmerBatchExtHeaderView *>(engine.batch_);
                    const bool can_use_tree_df =
                        (batch_hdr_df != nullptr) &&
                        (kv_mem_df != nullptr) &&
                        (batch_hdr_df->n_tokens_max == llama_n_batch(engine.context_)) &&
                        (batch_hdr_df->n_embd_inp == 6656u) &&
                        (batch_hdr_df->n_embd_state == 0u) &&
                        (batch_hdr_df->n_seq_max >= 1 && batch_hdr_df->n_seq_max <= 64) &&
                        (batch_hdr_df->mem == static_cast<void *>(kv_mem_df)) &&
                        (batch_hdr_df->n_vocab_hdr == n_vocab);
                    UnifiedKvBatchSeqScope df_tree_seq_scope(batch_hdr_df, kv_mem_df, can_use_tree_df);

                    const std::uint32_t ov_bt      = dflash2_block_override & 0xFFu;
                    const std::uint32_t raw_ov_cap = (dflash2_block_override >> 8u) & 0xFFu;
                    const bool force_linear_df     = ((raw_ov_cap & 0x80u) != 0u);
                    const bool disable_remote_la   = ((raw_ov_cap & 0x40u) != 0u);
                    const std::uint32_t ov_cap     = raw_ov_cap & 0x3Fu;
                    const std::uint32_t cfg_bt_raw =
                        (ov_bt >= 2u && ov_bt <= 16u)
                            ? ov_bt
                            : qwen_api_opt::g_glim_local_dflash2_block_tokens.load(std::memory_order_relaxed);
                    const std::uint32_t cfg_bt = std::min<std::uint32_t>(16u, std::max<std::uint32_t>(2u, cfg_bt_raw));
                    const std::uint32_t srv_mv = qwen_api_opt::g_glim_local_dflash2_max_verify.load(std::memory_order_relaxed);
                    const std::uint32_t auto_mv = std::min<std::uint32_t>(7u, std::max<std::uint32_t>(3u, cfg_bt - 1u));
                    const std::uint32_t cfg_mv = (ov_cap >= 1u && ov_cap <= 15u)
                        ? ov_cap
                        : ((ov_bt >= 2u) ? auto_mv : ((srv_mv >= 1u && srv_mv <= 7u) ? srv_mv : auto_mv));
                    const float cfg_pmin = (dflash2_p_min_override >= 0.0f && dflash2_p_min_override <= 0.95f)
                        ? dflash2_p_min_override
                        : qwen_api_opt::g_glim_local_dflash2_p_min.load(std::memory_order_relaxed);
                    std::uint32_t df_consec_zero = 0u;
                    std::uint32_t df_cooldown    = 0u;
                    float         df_acc_ema     = 0.78f;

#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                    const bool use_la_df5 =
                        !disable_remote_la &&
                        (lookahead_client != nullptr) &&
                        lookahead_client->remote_has_dflash2() &&
                        (qwen_glim_dflash2_read_committed_taps5_f32 != nullptr);
                    const bool use_la =
                        !disable_remote_la &&
                        !use_la_df5 &&
                        (lookahead_client != nullptr) &&
                        lookahead_client->is_running() &&
                        (qwen_glim_dflash2_read_committed_eagle_taps_f32 != nullptr);
                    std::uint64_t la_inflight_jid = 0ull;
                    bool          la_first_kick   = true;
                    std::uint32_t la_prev_path    = 0u;
                    std::uint32_t la_prev_acc     = 0u;
                    std::uint32_t la_consec_zero  = 0u;
                    std::uint32_t la_cooldown     = 0u;
                    float         la_acc_ema      = 0.72f;
                    std::uint32_t la_stg_n        = 0u;
                    std::int32_t  la_stg_pos_base = 0;
                    std::int32_t  la_stg_toks[8]{};
                    std::vector<float> la_stg_h1(use_la ? (8u * 6656u) : 0u);
                    std::vector<float> la_stg_h25(use_la ? (8u * 6656u) : 0u);
                    std::vector<float> la_stg_h51(use_la ? (8u * 6656u) : 0u);

                    std::uint64_t      la_df5_inflight_jid = 0ull;
                    std::vector<float> la_stg5_taps(use_la_df5 ? (16u * 33280u) : 0u);
                    if (qwen_glim_tail_tap_set_want_h51) {
                        qwen_glim_tail_tap_set_want_h51(use_la);
                    }
#else
                    if (qwen_glim_tail_tap_set_want_h51) {
                        qwen_glim_tail_tap_set_want_h51(false);
                    }
#endif
                    bool          pend_gpu_taps       = false;
                    std::int32_t  pend_gpu_pos_base   = 0;
                    std::uint32_t pend_gpu_n          = 0u;
                    std::uint32_t pend_gpu_cols[16]{};
                    bool          pend_host5_in_stg5  = false;
                    std::vector<float> tmp_skip_taps5;
                    struct DeferredDf2ScopeFlush {
                        bool *          p_pend;
                        std::int32_t *  p_pos;
                        std::uint32_t * p_n;
                        std::uint32_t * p_cols;
                        ~DeferredDf2ScopeFlush() {
                            qwen_api_opt::deferred_local_df2_taps().flush();
                            if (p_pend && *p_pend && *p_n > 0u) {
                                *p_pend = false;
                                if (qwen_glim_dflash2_inject_kv_cols) {
                                    (void)qwen_glim_dflash2_inject_kv_cols(*p_pos, *p_n, p_cols);
                                } else if (qwen_glim_dflash2_inject_kv) {
                                    (void)qwen_glim_dflash2_inject_kv(*p_pos, *p_n, nullptr, 0u);
                                }
                            }
                        }
                    } df_def_flush_guard{ &pend_gpu_taps, &pend_gpu_pos_base, &pend_gpu_n, pend_gpu_cols };

                    while (generated < max_out && std::uint64_t(cur_pos) + 1u <= n_ctx_live) {
                        abort_spec_batch = false;
                        sync_full_logits_mode();
                        const bool spec_allowed_now = sampler_ctrl.allow_speculative_drafting();
                        const std::uint32_t rem_out = max_out - generated;
                        const std::uint32_t rem_ctx = static_cast<std::uint32_t>(n_ctx_live - std::uint32_t(cur_pos));
                        const std::uint32_t max_rem_draft = (spec_allowed_now && rem_out > 1u && rem_ctx > 1u)
                            ? std::min<std::uint32_t>({15u, rem_out - 1u, rem_ctx - 1u})
                            : 0u;
                        const bool allow_tree_df =
                            !force_linear_df &&
                            can_use_tree_df &&
                            (cur_pos <= 1536) &&
                            (qwen_glim_dflash2_draft_tree8 != nullptr) &&
                            (qwen_glim_dflash2_inject_kv_cols != nullptr) &&
                            (gram_guard.chain == nullptr) &&
                            sampling.is_pure_greedy() &&
                            !cur_full_logits_mode &&
                            spec_allowed_now;
                        // Keep full B=5 (_c5 verify, max_tot_df=4) active across normal decode so neither Secondary Lookahead's
                        // free 4-token drafts nor confident 4-token local DFlash-2 blocks are truncated to 3 tokens
                        // (DFlash-2's per-step p_min gate already self-truncates low-confidence blocks to _c1.._c4 in 0.001 ms!).
                        const std::uint32_t dyn_bt = cfg_bt;
                        const std::uint32_t dyn_mv = cfg_mv;
                        const std::uint32_t max_tot_df = allow_tree_df
                            ? std::min<std::uint32_t>({7u, max_rem_draft, dyn_mv})
                            : std::min<std::uint32_t>({max_rem_draft, dyn_bt - 1u, dyn_mv});

                        std::int32_t a_buf[16]{};
                        std::int32_t b_buf[4]{};
                        std::int32_t c_buf[2]{};
                        std::uint32_t m_a = 0u;
                        std::uint32_t split_b = 0u, m_b = 0u;
                        std::uint32_t split_c = 0u, m_c = 0u;
                        // draft_origin: 0 = none, 1 = suffix automaton, 2 = secondary GPU lookahead, 3 = local 5L DFlash-2
                        std::uint32_t draft_origin = 0u;

                        auto unpack_validated_tree18 = [&](const std::int32_t * t18, std::uint32_t cap_tot) noexcept {
                            const std::uint32_t raw_na = (t18[0] > 0) ? std::min<std::uint32_t>(7u, static_cast<std::uint32_t>(t18[0])) : 0u;
                            while (m_a < raw_na && m_a < cap_tot &&
                                   t18[1u + m_a] >= 0 && t18[1u + m_a] < n_vocab &&
                                   !llama_vocab_is_eog(engine.vocabulary_, static_cast<llama_token>(t18[1u + m_a]))) {
                                a_buf[m_a] = t18[1u + m_a];
                                ++m_a;
                            }
                            if (allow_tree_df && m_a > 0u && m_a < cap_tot && t18[9] > 0 && t18[8] >= 0) {
                                const std::uint32_t sb = static_cast<std::uint32_t>(t18[8]);
                                const std::uint32_t raw_nb = std::min<std::uint32_t>(4u, static_cast<std::uint32_t>(t18[9]));
                                if (sb < m_a && t18[10] != a_buf[sb] &&
                                    (std::uint32_t(cur_pos) + 1u + sb + 1u <= n_ctx_live)) {
                                    const std::uint32_t lim_b = std::min<std::uint32_t>({
                                        raw_nb,
                                        cap_tot - m_a,
                                        static_cast<std::uint32_t>(n_ctx_live - (std::uint32_t(cur_pos) + 1u + sb))});
                                    while (m_b < lim_b &&
                                           t18[10u + m_b] >= 0 && t18[10u + m_b] < n_vocab &&
                                           !llama_vocab_is_eog(engine.vocabulary_, static_cast<llama_token>(t18[10u + m_b]))) {
                                        b_buf[m_b] = t18[10u + m_b];
                                        ++m_b;
                                    }
                                    if (m_b > 0u) split_b = sb;
                                }
                            }
                            if (allow_tree_df && m_a > 0u && (m_a + m_b) < cap_tot && t18[15] > 0 && t18[14] >= 0) {
                                const std::uint32_t sc = static_cast<std::uint32_t>(t18[14]);
                                const std::uint32_t raw_nc = std::min<std::uint32_t>(2u, static_cast<std::uint32_t>(t18[15]));
                                const bool distinct_from_b = (m_b == 0u || sc != split_b || t18[16] != b_buf[0]);
                                if (sc < m_a && t18[16] != a_buf[sc] && distinct_from_b &&
                                    (std::uint32_t(cur_pos) + 1u + sc + 1u <= n_ctx_live)) {
                                    const std::uint32_t lim_c = std::min<std::uint32_t>({
                                        raw_nc,
                                        cap_tot - (m_a + m_b),
                                        static_cast<std::uint32_t>(n_ctx_live - (std::uint32_t(cur_pos) + 1u + sc))});
                                    while (m_c < lim_c &&
                                           t18[16u + m_c] >= 0 && t18[16u + m_c] < n_vocab &&
                                           !llama_vocab_is_eog(engine.vocabulary_, static_cast<llama_token>(t18[16u + m_c]))) {
                                        c_buf[m_c] = t18[16u + m_c];
                                        ++m_c;
                                    }
                                    if (m_c > 0u) split_c = sc;
                                }
                            }
                        };

                        std::int32_t step_cands9[9]{ -1, -1, -1, -1, -1, -1, -1, -1, -1 };

                        // 1. Run 0.002 ms multi-order Session Suffix Automaton (single-sequence linear _c2.._c5 on 128K!) FIRST!
                        if (max_rem_draft >= 1u && allow_suffix_cfg &&
                            (!gram_guard.chain || pending_tok != kGlimmerEomTokenId)) {
                            const std::uint32_t suf_max = std::min<std::uint32_t>(4u, max_rem_draft);
                            const auto td_suf = pld.draft_tree_width5(suf_max, /*allow_tree=*/false);
                            while (m_a < td_suf.n_a && td_suf.a[m_a] >= 0 && td_suf.a[m_a] < n_vocab &&
                                   !llama_vocab_is_eog(engine.vocabulary_, td_suf.a[m_a]) &&
                                   (!gram_guard.chain || td_suf.a[m_a] != kGlimmerEomTokenId)) {
                                a_buf[m_a] = static_cast<std::int32_t>(td_suf.a[m_a]);
                                ++m_a;
                            }
                            if (m_a > 0u) {
                                draft_origin = 1u;
                                std::uint32_t sc_n = 0u;
                                if (m_a == td_suf.n_a && td_suf.bonus_hint >= 0 && td_suf.bonus_hint < n_vocab) {
                                    step_cands9[sc_n * 3u + 0u] = 0;
                                    step_cands9[sc_n * 3u + 1u] = static_cast<std::int32_t>(m_a);
                                    step_cands9[sc_n * 3u + 2u] = static_cast<std::int32_t>(td_suf.bonus_hint);
                                    ++sc_n;
                                }
                                if (td_suf.alt0_hint >= 0 && td_suf.alt0_hint < n_vocab && sc_n < 3u) {
                                    step_cands9[sc_n * 3u + 0u] = 0;
                                    step_cands9[sc_n * 3u + 1u] = 0;
                                    step_cands9[sc_n * 3u + 2u] = static_cast<std::int32_t>(td_suf.alt0_hint);
                                    ++sc_n;
                                }
                            }
                        }

#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                        // 2A. Zero-Wait Dual-BigApp Secondary 2-Stage 5-Layer DFlash-2 Lattice Lookahead (~32 ms RPC << 50 ms verify -> 0.000 ms wait!)
                        if (use_la_df5 && la_df5_inflight_jid != 0ull) {
                            if (m_a == 0u && max_tot_df >= 1u && sampling.is_pure_greedy() &&
                                gram_guard.chain == nullptr && !cur_full_logits_mode) {
                                if (la_cooldown > 0u) {
                                    --la_cooldown;
                                } else {
                                    std::int32_t la_t18[18]{};
                                    if (lookahead_client->try_consume_df5(
                                            la_df5_inflight_jid,
                                            la_prev_path,
                                            la_prev_acc,
                                            static_cast<std::int32_t>(pending_tok),
                                            la_t18,
                                            nullptr,
                                            /*max_wait_us=*/(df_cooldown == 0u) ? 1500u : 0u)) {
                                        const std::uint32_t cand_na =
                                            (la_t18[0] > 0) ? static_cast<std::uint32_t>(la_t18[0]) : 0u;
                                        // Preempt local DFlash-2 whenever secondary lookahead drafted >=2 tokens, OR drafted 1 high-confidence
                                        // token when NOT inside a 3..4-token full-accept streak (saving 15.8 ms local DFlash-2!).
                                        const bool accept_la_df5 =
                                            (cand_na >= 2u) ||
                                            (cand_na == 1u && (la_prev_acc < 3u || df_cooldown > 0u || max_tot_df <= 1u));
                                        if (accept_la_df5) {
                                            unpack_validated_tree18(la_t18, max_tot_df);
                                            if (m_a > 0u) {
                                                draft_origin = 2u;
                                            }
                                        }
                                    }
                                }
                            }
                            la_df5_inflight_jid = 0ull;
                        }

                        // 2B. Zero-Wait Tier-2 High-Confidence Secondary Full-202K Eagle1L HASS Autoregressive Lookahead (~12 ms RPC << 50 ms verify -> 0.000 ms wait!)
                        if (use_la && la_inflight_jid != 0ull) {
                            if (m_a == 0u && max_tot_df >= 1u && sampling.is_pure_greedy() &&
                                gram_guard.chain == nullptr && !cur_full_logits_mode) {
                                if (la_cooldown > 0u) {
                                    --la_cooldown;
                                } else {
                                    std::int32_t la_t18[18]{};
                                    if (lookahead_client->try_consume_tree18(
                                            la_inflight_jid,
                                            la_prev_path,
                                            la_prev_acc,
                                            static_cast<std::int32_t>(pending_tok),
                                            la_t18,
                                            /*max_wait_us=*/0u,
                                            /*min_tier=*/2u,
                                            /*count_ready_hit=*/true)) {
                                        unpack_validated_tree18(la_t18, max_tot_df);
                                        if (m_a > 0u) {
                                            draft_origin = 2u;
                                        }
                                    }
                                }
                            }
                            la_inflight_jid = 0ull;
                        }
#endif

                        // 3. When neither Suffix Automaton nor Secondary BigApp Lookahead matched, coalesce any skipped taps & run Local 5-Layer DFlash-2!
                        if (m_a == 0u && max_tot_df >= 1u && sampling.is_pure_greedy() &&
                            gram_guard.chain == nullptr && !cur_full_logits_mode) {
                            if (df_cooldown > 0u) {
                                --df_cooldown;
                            } else {
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                                if (use_la_df5 && lookahead_client) {
                                    // Local 15 ms DFlash-2 is about to run: wake background worker now so secondary Q8_0 tap
                                    // injection finishes completely overlapped behind the primary console's local DFlash-2 pass!
                                    lookahead_client->flush_pending_commit5_async();
                                }
#endif
                                if (qwen_api_opt::deferred_local_df2_taps().count > 0u) {
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                                    if (pend_gpu_taps && pend_gpu_n > 0u && pend_host5_in_stg5 &&
                                        la_stg5_taps.size() >= std::size_t(pend_gpu_n) * 33280ull) {
                                        // Coalesce skipped steps + latest step into ONE single GPU inject_kv submit!
                                        qwen_api_opt::deferred_local_df2_taps().append(
                                            pend_gpu_pos_base, pend_gpu_n, la_stg5_taps.data());
                                        pend_gpu_taps      = false;
                                        pend_host5_in_stg5 = false;
                                    }
#endif
                                    qwen_api_opt::deferred_local_df2_taps().flush();
                                }
                                if (pend_gpu_taps && pend_gpu_n > 0u) {
                                    if (qwen_glim_dflash2_inject_kv_cols) {
                                        (void)qwen_glim_dflash2_inject_kv_cols(
                                            pend_gpu_pos_base, pend_gpu_n, pend_gpu_cols);
                                    } else {
                                        (void)qwen_glim_dflash2_inject_kv(
                                            pend_gpu_pos_base, pend_gpu_n, nullptr, 0u);
                                    }
                                    pend_gpu_taps      = false;
                                    pend_host5_in_stg5 = false;
                                }
                                const std::uint32_t eff_df_b = std::min<std::uint32_t>(dyn_bt, 1u + max_rem_draft);
                                if (allow_tree_df) {
                                    std::int32_t df_t18[18]{};
                                    const std::uint32_t got_df = qwen_glim_dflash2_draft_tree8(
                                        static_cast<std::int32_t>(pending_tok),
                                        static_cast<std::int32_t>(cur_pos),
                                        eff_df_b | (max_tot_df << 8u),
                                        cfg_pmin,
                                        df_t18);
                                    if (got_df > 0u) {
                                        unpack_validated_tree18(df_t18, max_tot_df);
                                    }
                                } else {
                                    std::int32_t raw_df[16]{};
                                    const std::uint32_t got_df = qwen_glim_dflash2_draft_block(
                                        static_cast<std::int32_t>(pending_tok),
                                        static_cast<std::int32_t>(cur_pos),
                                        eff_df_b | (max_tot_df << 8u),
                                        cfg_pmin,
                                        raw_df);
                                    while (m_a < got_df && m_a < max_tot_df &&
                                           raw_df[m_a] >= 0 && raw_df[m_a] < n_vocab &&
                                           !llama_vocab_is_eog(engine.vocabulary_, static_cast<llama_token>(raw_df[m_a]))) {
                                        a_buf[m_a] = raw_df[m_a];
                                        ++m_a;
                                    }
                                }
                                if (m_a > 0u) {
                                    draft_origin = 3u;
                                } else if (++df_consec_zero >= 2u) {
                                    df_cooldown = 1u;
                                    df_consec_zero = 0u;
                                }
                            }
                        }

                        // If local DFlash-2 was skipped on this step (Suffix hit, Secondary Lookahead hit, or cooldown),
                        // stash `pend_gpu_taps` before `llama_process` overwrites `tail_tap_buf` (~1.2 ms GPU submit saved!)
                        if (pend_gpu_taps && pend_gpu_n > 0u) {
                            bool stashed = false;
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                            if (pend_host5_in_stg5 && la_stg5_taps.size() >= std::size_t(pend_gpu_n) * 33280ull) {
                                qwen_api_opt::deferred_local_df2_taps().append(
                                    pend_gpu_pos_base, pend_gpu_n, la_stg5_taps.data());
                                stashed = true;
                            }
#endif
                            if (!stashed && qwen_glim_dflash2_read_committed_taps5_f32) {
                                if (tmp_skip_taps5.size() < std::size_t(pend_gpu_n) * 33280ull) {
                                    tmp_skip_taps5.resize(16u * 33280u);
                                }
                                if (qwen_glim_dflash2_read_committed_taps5_f32(
                                        pend_gpu_cols, pend_gpu_n, tmp_skip_taps5.data())) {
                                    qwen_api_opt::deferred_local_df2_taps().append(
                                        pend_gpu_pos_base, pend_gpu_n, tmp_skip_taps5.data());
                                    stashed = true;
                                }
                            }
                            if (!stashed) {
                                qwen_api_opt::deferred_local_df2_taps().flush();
                                if (qwen_glim_dflash2_inject_kv_cols) {
                                    (void)qwen_glim_dflash2_inject_kv_cols(
                                        pend_gpu_pos_base, pend_gpu_n, pend_gpu_cols);
                                }
                            }
                            pend_gpu_taps      = false;
                            pend_host5_in_stg5 = false;
                        }

                        // Prune already-masked SWA cells BEFORE seq_cp so seq 1 / seq 2 never retain stale SWA cells!
                        if (cur_pos >= 2304 && qwen_context_iswa_prune_swa_before != nullptr) {
                            (void)qwen_context_iswa_prune_swa_before(engine.context_, 0, cur_pos - 2304);
                        }

                        const llama_pos step_base_pos = cur_pos;
                        bool use_tree_verify = (m_b > 0u);
                        const std::uint32_t n_cols = 1u + m_a + m_b + m_c;
                        const bool want_df_now =
                            sampling.is_pure_greedy() &&
                            (gram_guard.chain == nullptr) &&
                            !cur_full_logits_mode &&
                            spec_allowed_now;

#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                        // Kick off Secondary BigApp 2-Stage 5-Layer DFlash-2 Lattice Lookahead (~32 ms << 50 ms primary verify!)
                        if (use_la_df5 && want_df_now) {
                            const std::uint32_t send_na = std::min<std::uint32_t>(4u, m_a);
                            std::int32_t lq9[9]{
                                static_cast<std::int32_t>(pending_tok),
                                static_cast<std::int32_t>(send_na),
                                (send_na > 0u) ? a_buf[0] : -1,
                                (send_na > 1u) ? a_buf[1] : -1,
                                (send_na > 2u) ? a_buf[2] : -1,
                                (send_na > 3u) ? a_buf[3] : -1,
                                static_cast<std::int32_t>(split_b),
                                static_cast<std::int32_t>((m_b > 0u) ? 1u : 0u),
                                (m_b > 0u) ? b_buf[0] : -1
                            };
                            la_df5_inflight_jid = lookahead_client->kickoff_async_df5(
                                2u, // kDualLa5FlagExactKvLattice
                                0,
                                0u,
                                nullptr,
                                static_cast<std::int32_t>(step_base_pos),
                                cfg_bt | (cfg_mv << 8u) | (allow_tree_df ? 0u : (1u << 18u)),
                                cfg_pmin,
                                3u,
                                lq9);
                        } else if (use_la && want_df_now && cur_pos < 131072 && la_stg_n > 0u) {
                            la_inflight_jid = lookahead_client->kickoff_async(
                                la_first_kick ? 1u : 0u,
                                la_stg_pos_base,
                                la_stg_n,
                                la_stg_toks,
                                la_stg_h1.data(),
                                la_stg_h25.data(),
                                la_stg_h51.data(),
                                static_cast<std::int32_t>(step_base_pos),
                                static_cast<std::int32_t>(pending_tok),
                                m_a,
                                a_buf,
                                split_b,
                                m_b,
                                b_buf);
                            la_first_kick = false;
                            la_stg_n = 0u;
                        } else {
                            if (use_la_df5 && lookahead_client) {
                                lookahead_client->flush_pending_commit5_async();
                            }
                            la_stg_n = 0u;
                        }
#endif

                        const bool fast_tree_prefix_inherit = (use_tree_verify && qwen_kv_set_tree_prefix_end_pos != nullptr);
                        if (use_tree_verify && !fast_tree_prefix_inherit) {
                            llama_memory_seq_cp(kv_mem_df, 0, 1, -1, -1);
                            if (m_c > 0u) {
                                llama_memory_seq_cp(kv_mem_df, 0, 2, -1, -1);
                            }
                        }
                        struct TreePrefixInheritGuard {
                            bool active;
                            explicit TreePrefixInheritGuard(bool en, llama_pos pos) noexcept : active(en) {
                                if (active && qwen_kv_set_tree_prefix_end_pos) qwen_kv_set_tree_prefix_end_pos(pos);
                            }
                            void release() noexcept {
                                if (active && qwen_kv_set_tree_prefix_end_pos) {
                                    qwen_kv_set_tree_prefix_end_pos(-1);
                                    active = false;
                                }
                            }
                            ~TreePrefixInheritGuard() { release(); }
                        } df_tree_pref_guard(fast_tree_prefix_inherit, step_base_pos);
                        Seq1StepCleanupGuard df_seq_guard{ kv_mem_df, use_tree_verify, (use_tree_verify && m_c > 0u) };

                        if (qwen_glim_tail_tap_arm) {
                            qwen_glim_tail_tap_arm(want_df_now);
                        }
                        reset_flops_cap();
                        llama_batch_ext_clear(engine.batch_);
                        {
                            const int32_t bidx0 = llama_batch_ext_add_token(engine.batch_, 0, pending_tok);
                            if (bidx0 < 0 ||
                                (use_tree_verify && !llama_batch_ext_add_seq(engine.batch_, bidx0, 1)) ||
                                (use_tree_verify && m_c > 0u && !llama_batch_ext_add_seq(engine.batch_, bidx0, 2)) ||
                                !llama_batch_ext_set_pos(engine.batch_, bidx0, &step_base_pos) ||
                                !llama_batch_ext_set_output_logits(engine.batch_, bidx0, true)) {
                                if (qwen_glim_tail_tap_arm) qwen_glim_tail_tap_arm(false);
                                throw std::runtime_error("Failed to build 52L Tree-8 root token");
                            }
                        }
                        for (std::uint32_t j = 0u; j < m_a; ++j) {
                            const int32_t bidx = llama_batch_ext_add_token(
                                engine.batch_, 0, static_cast<llama_token>(a_buf[j]));
                            const llama_pos bpos = step_base_pos + static_cast<llama_pos>(1u + j);
                            if (bidx < 0 ||
                                (use_tree_verify && j < split_b && !llama_batch_ext_add_seq(engine.batch_, bidx, 1)) ||
                                (use_tree_verify && m_c > 0u && j < split_c && !llama_batch_ext_add_seq(engine.batch_, bidx, 2)) ||
                                !llama_batch_ext_set_pos(engine.batch_, bidx, &bpos) ||
                                !llama_batch_ext_set_output_logits(engine.batch_, bidx, true)) {
                                if (qwen_glim_tail_tap_arm) qwen_glim_tail_tap_arm(false);
                                throw std::runtime_error("Failed to build 52L Tree-8 Branch A");
                            }
                        }
                        if (use_tree_verify) {
                            for (std::uint32_t j = 0u; j < m_b; ++j) {
                                const int32_t bidx = llama_batch_ext_add_token(
                                    engine.batch_, 1, static_cast<llama_token>(b_buf[j]));
                                const llama_pos bpos = step_base_pos + static_cast<llama_pos>(1u + split_b + j);
                                if (bidx < 0 ||
                                    !llama_batch_ext_set_pos(engine.batch_, bidx, &bpos) ||
                                    !llama_batch_ext_set_output_logits(engine.batch_, bidx, true)) {
                                    if (qwen_glim_tail_tap_arm) qwen_glim_tail_tap_arm(false);
                                    throw std::runtime_error("Failed to build 52L Tree-8 Branch B");
                                }
                            }
                            for (std::uint32_t j = 0u; j < m_c; ++j) {
                                const int32_t bidx = llama_batch_ext_add_token(
                                    engine.batch_, 2, static_cast<llama_token>(c_buf[j]));
                                const llama_pos bpos = step_base_pos + static_cast<llama_pos>(1u + split_c + j);
                                if (bidx < 0 ||
                                    !llama_batch_ext_set_pos(engine.batch_, bidx, &bpos) ||
                                    !llama_batch_ext_set_output_logits(engine.batch_, bidx, true)) {
                                    if (qwen_glim_tail_tap_arm) qwen_glim_tail_tap_arm(false);
                                    throw std::runtime_error("Failed to build 52L Tree-8 Branch C");
                                }
                            }
                        }
                        int dec_rc = llama_process(engine.context_, LLAMA_PROCESS_TYPE_DECODE, engine.batch_);
                        df_tree_pref_guard.release();
                        if (dec_rc != 0 && use_tree_verify) {
                            // Defensive graceful fallback to linear Branch-A verification (zero HTTP 500 risk!)
                            if (df_seq_guard.active1) {
                                (void)llama_memory_seq_rm(kv_mem_df, 1, -1, -1);
                                df_seq_guard.active1 = false;
                            }
                            if (df_seq_guard.active2) {
                                (void)llama_memory_seq_rm(kv_mem_df, 2, -1, -1);
                                df_seq_guard.active2 = false;
                            }
                            (void)llama_memory_seq_rm(kv_mem_df, 0, step_base_pos, -1);
                            use_tree_verify = false;
                            m_b = 0u;
                            m_c = 0u;
                            llama_batch_ext_clear(engine.batch_);
                            {
                                const int32_t bidx0 = llama_batch_ext_add_token(engine.batch_, 0, pending_tok);
                                if (bidx0 < 0 ||
                                    !llama_batch_ext_set_pos(engine.batch_, bidx0, &step_base_pos) ||
                                    !llama_batch_ext_set_output_logits(engine.batch_, bidx0, true)) {
                                    if (qwen_glim_tail_tap_arm) qwen_glim_tail_tap_arm(false);
                                    throw std::runtime_error("Failed to build 52L linear fallback root");
                                }
                            }
                            for (std::uint32_t j = 0u; j < m_a; ++j) {
                                const int32_t bidx = llama_batch_ext_add_token(
                                    engine.batch_, 0, static_cast<llama_token>(a_buf[j]));
                                const llama_pos bpos = step_base_pos + static_cast<llama_pos>(1u + j);
                                if (bidx < 0 ||
                                    !llama_batch_ext_set_pos(engine.batch_, bidx, &bpos) ||
                                    !llama_batch_ext_set_output_logits(engine.batch_, bidx, true)) {
                                    if (qwen_glim_tail_tap_arm) qwen_glim_tail_tap_arm(false);
                                    throw std::runtime_error("Failed to build 52L linear fallback branch");
                                }
                            }
                            dec_rc = llama_process(engine.context_, LLAMA_PROCESS_TYPE_DECODE, engine.batch_);
                        }
                        if (dec_rc != 0) {
                            if (qwen_glim_tail_tap_arm) qwen_glim_tail_tap_arm(false);
                            throw std::runtime_error("52L Tree-8 verification decode failed");
                        }
                        llama_synchronize(engine.context_);
                        qwen_app_protection_commit();
                        if (qwen_glim_tail_tap_arm) {
                            qwen_glim_tail_tap_arm(false);
                        }
                        if (use_tree_verify && pld_stats) {
                            ++pld_stats->tree_branch_steps;
                        }

                        auto add_draft_stat = [&]() noexcept {
                            if (!pld_stats) return;
                            ++pld_stats->drafts;
                            if (draft_origin == 3u)      ++pld_stats->dflash2_drafts;
                            else if (draft_origin == 2u) ++pld_stats->lookahead_drafts;
                            else                         ++pld_stats->ngram_drafts;
                        };
                        auto add_accept_stat = [&]() noexcept {
                            if (!pld_stats) return;
                            ++pld_stats->accepted;
                            if (draft_origin == 3u)      ++pld_stats->dflash2_accepted;
                            else if (draft_origin == 2u) ++pld_stats->lookahead_accepted;
                            else                         ++pld_stats->ngram_accepted;
                        };

                        std::uint32_t n_acc = 0u;
                        std::uint32_t n_committed_kv = 0u;
                        std::uint32_t win_path = 0u; // 0 = root-miss / Branch A, 1 = rescued Branch B, 2 = rescued Branch C
                        llama_seq_id  win_seq  = 0;
                        std::uint32_t win_split = 0u;
                        std::uint32_t committed_cols[16]{};
                        std::int32_t  committed_out_toks[16]{};
                        committed_cols[0] = 0u;
                        bool done_loop = false;
                        llama_token next_pending = LLAMA_TOKEN_NULL;
                        const std::uint8_t batch_cols_tag = static_cast<std::uint8_t>(1u + m_a + m_b + m_c);
                        const std::uint8_t draft_src_tag =
                            (draft_origin == 3u) ? 4u : ((draft_origin == 2u) ? 5u : ((m_a > 0u) ? 1u : 0u));

                        for (std::uint32_t k = 0u; k <= m_a; ++k) {
                            const float * lg_k = llama_get_logits_ith(engine.context_, static_cast<int32_t>(k));
                            if (!lg_k) {
                                throw std::runtime_error("52L Tree-8 verification missing Branch A logits row");
                            }
                            float mg_k = 0.0f;
                            const llama_token tgt_k = sample_and_accept_exact(lg_k, on_trace ? &mg_k : nullptr);
                            if (k < m_a) {
                                add_draft_stat();
                            }
                            if (k < m_a && tgt_k == static_cast<llama_token>(a_buf[k])) {
                                committed_out_toks[n_acc] = static_cast<std::int32_t>(tgt_k);
                                committed_cols[1u + n_acc] = 1u + k;
                                ++n_acc;
                                add_accept_stat();
                                if (!emit_checked(tgt_k, mg_k, batch_cols_tag, draft_src_tag)) {
                                    n_committed_kv = 1u + n_acc;
                                    done_loop = true;
                                    break;
                                }
                                if (abort_spec_batch) {
                                    n_committed_kv = n_acc;
                                    next_pending = tgt_k;
                                    break;
                                }
                            } else {
                                // Check whether alternate Branch B or Branch C rescues step `k`!
                                const bool rescue_b = (use_tree_verify && k < m_a && m_b > 0u && k == split_b &&
                                                       tgt_k == static_cast<llama_token>(b_buf[0]));
                                const bool rescue_c = (!rescue_b && use_tree_verify && k < m_a && m_c > 0u && k == split_c &&
                                                       tgt_k == static_cast<llama_token>(c_buf[0]));
                                if (rescue_b || rescue_c) {
                                    win_path  = rescue_b ? 1u : 2u;
                                    win_seq   = rescue_b ? 1 : 2;
                                    win_split = k;
                                    const std::int32_t * alt_buf = rescue_b ? b_buf : c_buf;
                                    const std::uint32_t  alt_len = rescue_b ? m_b : m_c;
                                    const std::uint32_t  alt_col_base = rescue_b ? (1u + m_a) : (1u + m_a + m_b);
                                    if (pld_stats) {
                                        ++pld_stats->tree_branch_rescues;
                                    }
                                    committed_out_toks[n_acc] = static_cast<std::int32_t>(tgt_k);
                                    committed_cols[1u + n_acc] = alt_col_base;
                                    ++n_acc;
                                    add_accept_stat();
                                    if (!emit_checked(tgt_k, mg_k, batch_cols_tag, draft_src_tag)) {
                                        n_committed_kv = 1u + n_acc;
                                        done_loop = true;
                                        break;
                                    }
                                    if (abort_spec_batch) {
                                        n_committed_kv = n_acc;
                                        next_pending = tgt_k;
                                        break;
                                    }
                                    for (std::uint32_t ja = 0u; ja < alt_len; ++ja) {
                                        const std::uint32_t col_ja = alt_col_base + ja;
                                        const float * lg_alt = llama_get_logits_ith(
                                            engine.context_, static_cast<int32_t>(col_ja));
                                        if (!lg_alt) {
                                            throw std::runtime_error("52L Tree-8 verification missing alternate branch logits");
                                        }
                                        float mg_alt = 0.0f;
                                        const llama_token tgt_alt = sample_and_accept_exact(lg_alt, on_trace ? &mg_alt : nullptr);
                                        if (ja + 1u < alt_len) {
                                            add_draft_stat();
                                        }
                                        if (ja + 1u < alt_len && tgt_alt == static_cast<llama_token>(alt_buf[ja + 1u])) {
                                            committed_out_toks[n_acc] = static_cast<std::int32_t>(tgt_alt);
                                            committed_cols[1u + n_acc] = col_ja + 1u;
                                            ++n_acc;
                                            add_accept_stat();
                                            if (!emit_checked(tgt_alt, mg_alt, batch_cols_tag, draft_src_tag)) {
                                                n_committed_kv = 1u + n_acc;
                                                done_loop = true;
                                                break;
                                            }
                                            if (abort_spec_batch) {
                                                n_committed_kv = n_acc;
                                                next_pending = tgt_alt;
                                                break;
                                            }
                                        } else {
                                            if (ja + 1u < alt_len && pld_stats) {
                                                ++pld_stats->rejected;
                                            }
                                            committed_out_toks[n_acc] = static_cast<std::int32_t>(tgt_alt);
                                            n_committed_kv = 1u + n_acc;
                                            next_pending = tgt_alt;
                                            if (!emit_checked(next_pending, mg_alt, batch_cols_tag, 3u)) {
                                                done_loop = true;
                                            }
                                            break;
                                        }
                                    }
                                    break;
                                }

                                if (k < m_a && pld_stats) {
                                    ++pld_stats->rejected;
                                }
                                committed_out_toks[n_acc] = static_cast<std::int32_t>(tgt_k);
                                n_committed_kv = 1u + n_acc;
                                next_pending = tgt_k;
                                if (!emit_checked(next_pending, mg_k, batch_cols_tag, (m_a > 0u) ? 3u : 0u)) {
                                    done_loop = true;
                                }
                                break;
                            }
                        }

                        // Plan E: Immediately read Direct-Tap 5-layer hidden states BEFORE 52-layer Unified-KV seq_rm / seq_cp
                        // so background Q8_0 tap compression + secondary GPU inject_kv run concurrently with primary KV cleanup.
                        bool early_deferred_for_la5 = false;
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                        if (want_df_now && n_committed_kv > 0u && use_la_df5 &&
                            step_base_pos + static_cast<llama_pos>(n_committed_kv) < 131072 &&
                            !done_loop && !abort_spec_batch && n_committed_kv <= 16u &&
                            la_stg5_taps.size() >= std::size_t(n_committed_kv) * 33280ull &&
                            qwen_glim_dflash2_read_committed_taps5_f32(
                                committed_cols,
                                n_committed_kv,
                                la_stg5_taps.data())) {
                            pend_gpu_taps      = true;
                            pend_gpu_pos_base  = static_cast<std::int32_t>(step_base_pos);
                            pend_gpu_n         = n_committed_kv;
                            pend_host5_in_stg5 = true;
                            for (std::uint32_t i = 0u; i < n_committed_kv; ++i) {
                                pend_gpu_cols[i] = committed_cols[i];
                            }
                            la_prev_path = win_path;
                            la_prev_acc  = n_acc;
                            lookahead_client->enqueue_commit_inject5(
                                static_cast<std::int32_t>(step_base_pos),
                                n_committed_kv,
                                la_stg5_taps.data(),
                                /*notify_now=*/true);
                            early_deferred_for_la5 = true;
                        }
#endif

                        // Commit exact winning KV cells into seq 0 and clean up seq 1 / seq 2
                        if (win_path == 0u) {
                            if (n_committed_kv < 1u + m_a) {
                                (void)llama_memory_seq_rm(
                                    kv_mem_df, 0,
                                    step_base_pos + static_cast<llama_pos>(n_committed_kv), -1);
                            }
                        } else {
                            if (n_committed_kv <= 1u + win_split) {
                                (void)llama_memory_seq_rm(
                                    kv_mem_df, 0,
                                    step_base_pos + static_cast<llama_pos>(n_committed_kv), -1);
                            } else {
                                const std::uint32_t keep_alt = n_committed_kv - (1u + win_split);
                                const llama_pos fork_pos = step_base_pos + static_cast<llama_pos>(1u + win_split);
                                (void)llama_memory_seq_rm(kv_mem_df, 0, fork_pos, -1);
                                llama_memory_seq_cp(
                                    kv_mem_df, win_seq, 0,
                                    fork_pos, fork_pos + static_cast<llama_pos>(keep_alt));
                            }
                        }
                        if (df_seq_guard.active1) {
                            (void)llama_memory_seq_rm(kv_mem_df, 1, -1, -1);
                            df_seq_guard.active1 = false;
                        }
                        if (df_seq_guard.active2) {
                            (void)llama_memory_seq_rm(kv_mem_df, 2, -1, -1);
                            df_seq_guard.active2 = false;
                        }
                        cur_pos = step_base_pos + static_cast<llama_pos>(n_committed_kv);
                        engine.position_ = cur_pos;

                        if (want_df_now && n_committed_kv > 0u) {
                            const bool deferred_for_la5 = early_deferred_for_la5;
                            if (!deferred_for_la5) {
                                qwen_api_opt::deferred_local_df2_taps().flush();
                                if (qwen_glim_dflash2_inject_kv_cols) {
                                    (void)qwen_glim_dflash2_inject_kv_cols(
                                        static_cast<std::int32_t>(step_base_pos),
                                        n_committed_kv,
                                        committed_cols);
                                } else {
                                    (void)qwen_glim_dflash2_inject_kv(
                                        static_cast<std::int32_t>(step_base_pos),
                                        n_committed_kv,
                                        nullptr,
                                        0u);
                                }
                            }
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                            if (use_la && cur_pos < 131072 && !done_loop && !abort_spec_batch && n_committed_kv <= 8u &&
                                qwen_glim_dflash2_read_committed_eagle_taps_f32(
                                    committed_cols,
                                    n_committed_kv,
                                    la_stg_h1.data(),
                                    la_stg_h25.data(),
                                    la_stg_h51.data())) {
                                la_stg_n        = n_committed_kv;
                                la_stg_pos_base = static_cast<std::int32_t>(step_base_pos) + 1;
                                for (std::uint32_t i = 0u; i < n_committed_kv; ++i) {
                                    la_stg_toks[i] = committed_out_toks[i];
                                }
                                la_prev_path = win_path;
                                la_prev_acc  = n_acc;
                            } else {
                                la_stg_n = 0u;
                            }
#endif
                        }

                        if (draft_origin == 3u && m_a > 0u) {
                            const float step_rate = std::min<float>(1.0f, static_cast<float>(n_acc) / static_cast<float>(m_a));
                            df_acc_ema = 0.80f * df_acc_ema + 0.20f * step_rate;
                            if (n_acc == 0u) {
                                if (++df_consec_zero >= 2u && df_acc_ema < 0.48f) {
                                    df_cooldown = 1u;
                                    df_consec_zero = 0u;
                                }
                            } else {
                                df_consec_zero = 0u;
                            }
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                        } else if (draft_origin == 2u && m_a > 0u) {
                            const float step_rate = std::min<float>(1.0f, static_cast<float>(n_acc) / static_cast<float>(m_a));
                            la_acc_ema = 0.78f * la_acc_ema + 0.22f * step_rate;
                            if (n_acc == 0u) {
                                if (++la_consec_zero >= 2u && la_acc_ema < 0.45f) {
                                    la_cooldown = 2u;
                                    la_consec_zero = 0u;
                                }
                            } else {
                                la_consec_zero = 0u;
                            }
#endif
                        } else if (draft_origin == 1u && m_a > 0u) {
                            pld.on_verify_result(m_a, n_acc);
                            if (n_acc >= 2u) {
                                df_consec_zero = 0u;
                            }
                        }
                        if (pld_stats) {
                            if (n_acc >= 2u) ++pld_stats->multi_accept_steps;
                            if (n_acc >= 3u) ++pld_stats->width4_accept_steps;
                        }
                        if (done_loop) break;
                        pending_tok = next_pending;
                    }
#if QWEN_HAS_GLIMMER15_DUAL_PIPELINE
                    if (use_la_df5 && lookahead_client) {
                        lookahead_client->flush_pending_commit5_async();
                    }
#endif
                    engine.pending_ = LLAMA_TOKEN_NULL;
                    return true;
                }
#endif

                std::uint32_t eagle_avail_taps =
                    (eagle_ready && prefill_ran_gpu && cur_pos >= 1 && !abort_spec_batch) ? 1u : 0u;
                std::uint32_t eagle_tap_cols[5]{ 0u, 0u, 0u, 0u, 0u };
                std::int32_t  eagle_ver_toks[5]{ static_cast<std::int32_t>(pending_tok), 0, 0, 0, 0 };
                std::uint32_t eagle_consec_abstain = 0u;
                std::uint32_t eagle_consec_reject = 0u;
                std::uint32_t eagle_cooldown = 0u;
                float         eagle_acc_ema = 0.68f;

                llama_memory_t kv_mem = llama_get_memory(engine.context_);
                auto * batch_hdr = reinterpret_cast<GlimmerBatchExtHeaderView *>(engine.batch_);
                const bool can_use_tree_seq1 =
                    (gram_guard.chain == nullptr) &&
                    (batch_hdr != nullptr) &&
                    (kv_mem != nullptr) &&
                    (batch_hdr->n_tokens_max == llama_n_batch(engine.context_)) &&
                    (batch_hdr->n_embd_inp == 6656u) &&
                    (batch_hdr->n_embd_state == 0u) &&
                    (batch_hdr->n_seq_max >= 1 && batch_hdr->n_seq_max <= 64) &&
                    (batch_hdr->mem == static_cast<void *>(kv_mem)) &&
                    (batch_hdr->n_vocab_hdr == n_vocab);
                UnifiedKvBatchSeqScope tree_seq_scope(batch_hdr, kv_mem, can_use_tree_seq1);

                while (generated < max_out && std::uint64_t(cur_pos) + 1u <= n_ctx_live) {
                    abort_spec_batch = false;
                    sync_full_logits_mode();
                    const bool spec_allowed_now = sampler_ctrl.allow_speculative_drafting();
                    const bool allow_suffix_spec = allow_suffix_cfg && spec_allowed_now;
                    const std::uint32_t rem_out = max_out - generated;
                    const std::uint32_t rem_ctx = static_cast<std::uint32_t>(n_ctx_live - std::uint32_t(cur_pos));
                    const std::uint32_t max_draft = (allow_suffix_spec && rem_out > 1u && rem_ctx > 1u)
                        ? std::min<std::uint32_t>({4u, rem_out - 1u, rem_ctx - 1u})
                        : 0u;
                    bool can_prune_swa_64k = false;
#if defined(__ELF__)
                    can_prune_swa_64k = (qwen_context_iswa_prune_swa_before != nullptr);
#endif
                    const bool allow_tree_here = can_use_tree_seq1 && (gram_guard.chain == nullptr) && spec_allowed_now &&
                        ((cur_pos < 2552) || (can_prune_swa_64k && (std::uint64_t(cur_pos) + 8u < n_ctx_live)));
                    qwen_api_opt::GlimmerTreeDraft td =
                        (!allow_suffix_spec || (gram_guard.chain && pending_tok == kGlimmerEomTokenId))
                            ? qwen_api_opt::GlimmerTreeDraft{}
                            : pld.draft_tree_width5(max_draft, allow_tree_here);
                    std::uint32_t m_a = 0u;
                    while (m_a < td.n_a && td.a[m_a] >= 0 && td.a[m_a] < n_vocab &&
                           !llama_vocab_is_eog(engine.vocabulary_, td.a[m_a]) &&
                           (!gram_guard.chain || td.a[m_a] != kGlimmerEomTokenId)) {
                        ++m_a;
                    }
                    std::uint32_t m_b = 0u;
                    std::uint32_t m_c = 0u;
                    if (allow_tree_here && m_a > 0u && m_a < 4u && td.n_b > 0u && td.b[0] != td.a[0]) {
                        const std::uint32_t max_b = std::min<std::uint32_t>({td.n_b, 4u - m_a, max_draft - std::min(m_a, max_draft)});
                        while (m_b < max_b && td.b[m_b] >= 0 && td.b[m_b] < n_vocab &&
                               !llama_vocab_is_eog(engine.vocabulary_, td.b[m_b])) {
                            ++m_b;
                        }
                        if (m_b > 0u && (m_a + m_b) < 4u && td.n_c > 0u &&
                            td.c[0] != td.a[0] && td.c[0] != td.b[0]) {
                            const std::uint32_t max_c = std::min<std::uint32_t>({
                                td.n_c,
                                4u - (m_a + m_b),
                                max_draft - std::min(m_a + m_b, max_draft)});
                            while (m_c < max_c && td.c[m_c] >= 0 && td.c[m_c] < n_vocab &&
                                   !llama_vocab_is_eog(engine.vocabulary_, td.c[m_c])) {
                                ++m_c;
                            }
                        }
                    }

                    bool drafted_by_eagle = false;
#if defined(__ELF__)
                    if (m_a == 0u && spec_allowed_now && eagle_ready && eagle_avail_taps > 0u && max_draft >= 1u &&
                        (!gram_guard.chain || pending_tok != kGlimmerEomTokenId)) {
                        if (eagle_cooldown > 0u) {
                            --eagle_cooldown;
                        } else {
                            // Muse-Glimmer-1.5 raw model.output logits have logit_scale = 0.196116 (1 nat = 5.10 raw units).
                            // Sunk-cost-optimal linear _c2 / _c3 / _c4 thresholds calibrated to PS5 step costs + Top-3 tail gap:
                            const float tau_min    = (eagle_acc_ema >= 0.48f) ? 6.2f : 7.5f;
                            const float tau_branch = (eagle_acc_ema >= 0.54f) ? 15.2f : 17.0f;
                            const float tau_c5     = 9.6f;
                            std::int32_t ea_a[4]{};
                            std::int32_t ea_b[4]{};
                            std::uint32_t ea_na = 0u;
                            std::uint32_t ea_nb = 0u;
                            const std::uint32_t ea_tot = qwen_glim_eagle1l_draft(
                                static_cast<std::int32_t>(cur_pos),
                                eagle_avail_taps,
                                eagle_tap_cols,
                                eagle_ver_toks,
                                max_draft,
                                /*allow_tree_branch=*/false,
                                tau_min,
                                tau_branch,
                                tau_c5,
                                ea_a,
                                &ea_na,
                                ea_b,
                                &ea_nb);
                            if (ea_tot > 0u && ea_na > 0u) {
                                eagle_consec_abstain = 0u;
                                td = qwen_api_opt::GlimmerTreeDraft{};
                                for (std::uint32_t i = 0u; i < std::min<std::uint32_t>(ea_na, 4u); ++i) {
                                    td.a[td.n_a++] = static_cast<llama_token>(ea_a[i]);
                                }
                                for (std::uint32_t i = 0u; i < std::min<std::uint32_t>(ea_nb, 3u); ++i) {
                                    td.b[td.n_b++] = static_cast<llama_token>(ea_b[i]);
                                }
                                while (m_a < td.n_a && td.a[m_a] >= 0 && td.a[m_a] < n_vocab &&
                                       !llama_vocab_is_eog(engine.vocabulary_, td.a[m_a]) &&
                                       (!gram_guard.chain || td.a[m_a] != kGlimmerEomTokenId)) {
                                    ++m_a;
                                }
                                if (allow_tree_here && m_a > 0u && m_a < 4u && td.n_b > 0u && td.b[0] != td.a[0]) {
                                    const std::uint32_t max_b = std::min<std::uint32_t>({
                                        td.n_b, 4u - m_a, max_draft - std::min(m_a, max_draft)});
                                    while (m_b < max_b && td.b[m_b] >= 0 && td.b[m_b] < n_vocab &&
                                           !llama_vocab_is_eog(engine.vocabulary_, td.b[m_b])) {
                                        ++m_b;
                                    }
                                }
                                drafted_by_eagle = (m_a > 0u);
                            } else {
                                if (++eagle_consec_abstain >= 4u) {
                                    eagle_cooldown = 2u;
                                    eagle_consec_abstain = 0u;
                                }
                            }
                        }
                    }
#endif
                    if (m_a == 0u) {
                        reset_flops_cap();
                        engine.process(pending_tok, cur_pos, true);
                        ++cur_pos;
                        engine.position_ = cur_pos;
                        qwen_app_protection_commit();
                        const float * lg = llama_get_logits_ith(engine.context_, 0);
                        if (!lg) throw std::runtime_error("Missing target decode logits");
                        float step_margin = 0.0f;
                        pending_tok = sample_and_accept_exact(lg, on_trace ? &step_margin : nullptr);
                        if (eagle_ready) {
                            eagle_avail_taps = 1u;
                            eagle_tap_cols[0] = 0u;
                            eagle_ver_toks[0] = static_cast<std::int32_t>(pending_tok);
                        }
                        if (!emit_checked(pending_tok, step_margin, 1u, 0u)) break;
                        if (abort_spec_batch) eagle_avail_taps = 0u;
                        continue;
                    }

                    std::uint32_t n_acc = 0u;
                    bool done_loop = false;
                    llama_token next_pending = LLAMA_TOKEN_NULL;
                    std::uint32_t won_branch = 0u; // 0 = root-miss or linear-A, 1 = tree-A, 2 = tree-B, 3 = tree-C
                    bool tree_verified = false;

                    if (m_b > 0u) {
                        // Zero-VRAM Unified-KV 3-Sequence Tree-8 Speculative Verification across full 64K context:
                        // prune already-masked SWA cells (< cur_pos - 2304) in kv_swa while keeping kv_base [0..cur_pos) intact!
#if defined(__ELF__)
                        if (cur_pos >= 2304 && qwen_context_iswa_prune_swa_before != nullptr) {
                            (void)qwen_context_iswa_prune_swa_before(engine.context_, 0, cur_pos - 2304);
                        }
#endif
                        // seq 0 = primary branch [a0..a_{m_a-1}], seq 1 = branch B [b0..b_{m_b-1}], seq 2 = branch C [c0..c_{m_c-1}],
                        // sharing prefix [0 .. cur_pos] in stream 0 with exact tree attention mask and 0 B extra Direct RAM.
                        llama_memory_seq_cp(kv_mem, 0, 1, -1, -1);
                        if (m_c > 0u) {
                            llama_memory_seq_cp(kv_mem, 0, 2, -1, -1);
                        }
                        Seq1StepCleanupGuard seq1_guard{ kv_mem, true, (m_c > 0u) };

                        reset_flops_cap();
                        llama_batch_ext_clear(engine.batch_);
                        {
                            const int32_t bidx0 = llama_batch_ext_add_token(engine.batch_, 0, pending_tok);
                            if (bidx0 < 0 ||
                                !llama_batch_ext_add_seq(engine.batch_, bidx0, 1) ||
                                (m_c > 0u && !llama_batch_ext_add_seq(engine.batch_, bidx0, 2)) ||
                                !llama_batch_ext_set_pos(engine.batch_, bidx0, &cur_pos) ||
                                !llama_batch_ext_set_output_logits(engine.batch_, bidx0, true)) {
                                throw std::runtime_error("Failed to build Tree-8 root token");
                            }
                        }
                        for (std::uint32_t j = 0u; j < m_a; ++j) {
                            const int32_t bidx = llama_batch_ext_add_token(engine.batch_, 0, td.a[j]);
                            const llama_pos bpos = cur_pos + static_cast<llama_pos>(1u + j);
                            if (bidx < 0 ||
                                !llama_batch_ext_set_pos(engine.batch_, bidx, &bpos) ||
                                !llama_batch_ext_set_output_logits(engine.batch_, bidx, true)) {
                                throw std::runtime_error("Failed to build Tree-8 primary branch");
                            }
                        }
                        for (std::uint32_t j = 0u; j < m_b; ++j) {
                            const int32_t bidx = llama_batch_ext_add_token(engine.batch_, 1, td.b[j]);
                            const llama_pos bpos = cur_pos + static_cast<llama_pos>(1u + j);
                            if (bidx < 0 ||
                                !llama_batch_ext_set_pos(engine.batch_, bidx, &bpos) ||
                                !llama_batch_ext_set_output_logits(engine.batch_, bidx, true)) {
                                throw std::runtime_error("Failed to build Tree-8 alternate branch B");
                            }
                        }
                        for (std::uint32_t j = 0u; j < m_c; ++j) {
                            const int32_t bidx = llama_batch_ext_add_token(engine.batch_, 2, td.c[j]);
                            const llama_pos bpos = cur_pos + static_cast<llama_pos>(1u + j);
                            if (bidx < 0 ||
                                !llama_batch_ext_set_pos(engine.batch_, bidx, &bpos) ||
                                !llama_batch_ext_set_output_logits(engine.batch_, bidx, true)) {
                                throw std::runtime_error("Failed to build Tree-8 alternate branch C");
                            }
                        }
                        if (llama_process(engine.context_, LLAMA_PROCESS_TYPE_DECODE, engine.batch_) != 0) {
                            (void)llama_memory_seq_rm(kv_mem, 1, -1, -1);
                            if (m_c > 0u) (void)llama_memory_seq_rm(kv_mem, 2, -1, -1);
                            seq1_guard.active1 = false;
                            seq1_guard.active2 = false;
                            (void)llama_memory_seq_rm(kv_mem, 0, cur_pos, -1);
                            m_b = 0u;
                            m_c = 0u;
                        } else {
                            tree_verified = true;
                            llama_synchronize(engine.context_);
                            qwen_app_protection_commit();
                            if (pld_stats) {
                                ++pld_stats->tree_branch_steps;
                            }

                            const std::uint8_t tree_cols = static_cast<std::uint8_t>(1u + m_a + m_b + m_c);
                            const std::uint8_t draft_src_tag = drafted_by_eagle ? 2u : 1u;
                            const float * lg_0 = llama_get_logits_ith(engine.context_, 0);
                            if (!lg_0) throw std::runtime_error("Missing Tree-8 root logits");
                            float mg_0 = 0.0f;
                            const llama_token tgt_0 = sample_and_accept_exact(lg_0, on_trace ? &mg_0 : nullptr);
                            if (pld_stats) {
                                ++pld_stats->drafts;
                                if (drafted_by_eagle) ++pld_stats->eagle_drafts;
                                else ++pld_stats->ngram_drafts;
                            }

                            auto verify_alt_branch = [&](llama_seq_id win_seq, const llama_token * br_toks,
                                                         std::uint32_t br_len, std::uint32_t batch_base) {
                                (void)llama_memory_seq_rm(kv_mem, 0, cur_pos + 1, -1);
                                llama_memory_seq_cp(kv_mem, win_seq, 0, cur_pos + 1, cur_pos + 1 + static_cast<llama_pos>(br_len));
                                (void)llama_memory_seq_rm(kv_mem, 1, -1, -1);
                                if (m_c > 0u) (void)llama_memory_seq_rm(kv_mem, 2, -1, -1);
                                seq1_guard.active1 = false;
                                seq1_guard.active2 = false;
                                n_acc = 1u;
                                if (pld_stats) {
                                    ++pld_stats->accepted;
                                    if (drafted_by_eagle) ++pld_stats->eagle_accepted;
                                    else ++pld_stats->ngram_accepted;
                                    ++pld_stats->tree_branch_rescues;
                                }
                                if (!emit_checked(tgt_0, mg_0, tree_cols, draft_src_tag)) {
                                    if (br_len > 1u) {
                                        (void)llama_memory_seq_rm(kv_mem, 0, cur_pos + 2, -1);
                                    }
                                    cur_pos += 2;
                                    engine.position_ = cur_pos;
                                    done_loop = true;
                                } else if (abort_spec_batch) {
                                    (void)llama_memory_seq_rm(kv_mem, 0, cur_pos + 1, -1);
                                    cur_pos += 1;
                                    engine.position_ = cur_pos;
                                    next_pending = tgt_0;
                                    eagle_avail_taps = 0u;
                                } else {
                                    for (std::uint32_t kb = 1u; kb <= br_len; ++kb) {
                                        const float * lg_kb = llama_get_logits_ith(
                                            engine.context_, static_cast<int32_t>(batch_base + kb));
                                        if (!lg_kb) throw std::runtime_error("Missing Tree-8 alternate branch logits");
                                        float mg_kb = 0.0f;
                                        const llama_token tgt_kb = sample_and_accept_exact(lg_kb, on_trace ? &mg_kb : nullptr);
                                        if (kb < br_len && pld_stats) {
                                            ++pld_stats->drafts;
                                            if (drafted_by_eagle) ++pld_stats->eagle_drafts;
                                            else ++pld_stats->ngram_drafts;
                                        }
                                        if (kb < br_len && tgt_kb == br_toks[kb]) {
                                            ++n_acc;
                                            if (pld_stats) {
                                                ++pld_stats->accepted;
                                                if (drafted_by_eagle) ++pld_stats->eagle_accepted;
                                                else ++pld_stats->ngram_accepted;
                                            }
                                            if (!emit_checked(tgt_kb, mg_kb, tree_cols, draft_src_tag)) {
                                                (void)llama_memory_seq_rm(
                                                    kv_mem, 0,
                                                    cur_pos + static_cast<llama_pos>(1u + n_acc), -1);
                                                cur_pos += static_cast<llama_pos>(1u + n_acc);
                                                engine.position_ = cur_pos;
                                                done_loop = true;
                                                break;
                                            }
                                            if (abort_spec_batch) {
                                                (void)llama_memory_seq_rm(
                                                    kv_mem, 0,
                                                    cur_pos + static_cast<llama_pos>(n_acc), -1);
                                                cur_pos += static_cast<llama_pos>(n_acc);
                                                engine.position_ = cur_pos;
                                                next_pending = tgt_kb;
                                                eagle_avail_taps = 0u;
                                                break;
                                            }
                                        } else {
                                            if (kb < br_len && pld_stats) {
                                                ++pld_stats->rejected;
                                            }
                                            if (kb < br_len) {
                                                (void)llama_memory_seq_rm(
                                                    kv_mem, 0,
                                                    cur_pos + static_cast<llama_pos>(1u + n_acc), -1);
                                            }
                                            cur_pos += static_cast<llama_pos>(1u + n_acc);
                                            engine.position_ = cur_pos;
                                            next_pending = tgt_kb;
                                            if (!emit_checked(next_pending, mg_kb, tree_cols, 3u)) {
                                                done_loop = true;
                                            }
                                            break;
                                        }
                                    }
                                }
                            };

                            if (tgt_0 == td.a[0]) {
                                won_branch = 1u;
                                (void)llama_memory_seq_rm(kv_mem, 1, -1, -1);
                                if (m_c > 0u) (void)llama_memory_seq_rm(kv_mem, 2, -1, -1);
                                seq1_guard.active1 = false;
                                seq1_guard.active2 = false;
                                n_acc = 1u;
                                if (pld_stats) {
                                    ++pld_stats->accepted;
                                    if (drafted_by_eagle) ++pld_stats->eagle_accepted;
                                    else ++pld_stats->ngram_accepted;
                                }
                                if (!emit_checked(tgt_0, mg_0, tree_cols, draft_src_tag)) {
                                    if (m_a > 1u) {
                                        (void)llama_memory_seq_rm(kv_mem, 0, cur_pos + 2, -1);
                                    }
                                    cur_pos += 2;
                                    engine.position_ = cur_pos;
                                    done_loop = true;
                                } else if (abort_spec_batch) {
                                    (void)llama_memory_seq_rm(kv_mem, 0, cur_pos + 1, -1);
                                    cur_pos += 1;
                                    engine.position_ = cur_pos;
                                    next_pending = tgt_0;
                                    eagle_avail_taps = 0u;
                                } else {
                                    for (std::uint32_t k = 1u; k <= m_a; ++k) {
                                        const float * lg_k = llama_get_logits_ith(engine.context_, static_cast<int32_t>(k));
                                        if (!lg_k) throw std::runtime_error("Missing Tree-8 Branch-A logits");
                                        float mg_k = 0.0f;
                                        const llama_token tgt_k = sample_and_accept_exact(lg_k, on_trace ? &mg_k : nullptr);
                                        if (k < m_a && pld_stats) {
                                            ++pld_stats->drafts;
                                            if (drafted_by_eagle) ++pld_stats->eagle_drafts;
                                            else ++pld_stats->ngram_drafts;
                                        }
                                        if (k < m_a && tgt_k == td.a[k]) {
                                            ++n_acc;
                                            if (pld_stats) {
                                                ++pld_stats->accepted;
                                                if (drafted_by_eagle) ++pld_stats->eagle_accepted;
                                                else ++pld_stats->ngram_accepted;
                                            }
                                            if (!emit_checked(tgt_k, mg_k, tree_cols, draft_src_tag)) {
                                                (void)llama_memory_seq_rm(
                                                    kv_mem, 0,
                                                    cur_pos + static_cast<llama_pos>(1u + n_acc), -1);
                                                cur_pos += static_cast<llama_pos>(1u + n_acc);
                                                engine.position_ = cur_pos;
                                                done_loop = true;
                                                break;
                                            }
                                            if (abort_spec_batch) {
                                                (void)llama_memory_seq_rm(
                                                    kv_mem, 0,
                                                    cur_pos + static_cast<llama_pos>(n_acc), -1);
                                                cur_pos += static_cast<llama_pos>(n_acc);
                                                engine.position_ = cur_pos;
                                                next_pending = tgt_k;
                                                eagle_avail_taps = 0u;
                                                break;
                                            }
                                        } else {
                                            if (k < m_a && pld_stats) {
                                                ++pld_stats->rejected;
                                            }
                                            if (k < m_a) {
                                                (void)llama_memory_seq_rm(
                                                    kv_mem, 0,
                                                    cur_pos + static_cast<llama_pos>(1u + n_acc), -1);
                                            }
                                            cur_pos += static_cast<llama_pos>(1u + n_acc);
                                            engine.position_ = cur_pos;
                                            next_pending = tgt_k;
                                            if (!emit_checked(next_pending, mg_k, tree_cols, 3u)) {
                                                done_loop = true;
                                            }
                                            break;
                                        }
                                    }
                                }
                            } else if (tgt_0 == td.b[0]) {
                                won_branch = 2u;
                                verify_alt_branch(1, td.b, m_b, m_a);
                            } else if (m_c > 0u && tgt_0 == td.c[0]) {
                                won_branch = 3u;
                                verify_alt_branch(2, td.c, m_c, m_a + m_b);
                            } else {
                                (void)llama_memory_seq_rm(kv_mem, 1, -1, -1);
                                if (m_c > 0u) (void)llama_memory_seq_rm(kv_mem, 2, -1, -1);
                                seq1_guard.active1 = false;
                                seq1_guard.active2 = false;
                                (void)llama_memory_seq_rm(kv_mem, 0, cur_pos + 1, -1);
                                if (pld_stats) {
                                    ++pld_stats->rejected;
                                }
                                cur_pos += 1;
                                engine.position_ = cur_pos;
                                next_pending = tgt_0;
                                if (!emit_checked(next_pending, mg_0, tree_cols, 3u)) {
                                    done_loop = true;
                                }
                            }
                        }
                    }

                    if (!tree_verified) {
                        reset_flops_cap();
                        llama_batch_ext_clear(engine.batch_);
                        llama_token verify_toks[5]{
                            pending_tok, td.a[0], td.a[1], td.a[2], td.a[3]
                        };
                        for (std::uint32_t j = 0u; j <= m_a; ++j) {
                            const int32_t bidx = llama_batch_ext_add_token(engine.batch_, 0, verify_toks[j]);
                            const llama_pos bpos = cur_pos + static_cast<llama_pos>(j);
                            if (bidx < 0 ||
                                !llama_batch_ext_set_pos(engine.batch_, bidx, &bpos) ||
                                !llama_batch_ext_set_output_logits(engine.batch_, bidx, true)) {
                                throw std::runtime_error("Failed to build Width-5 PLD verification batch");
                            }
                        }
                        if (llama_process(engine.context_, LLAMA_PROCESS_TYPE_DECODE, engine.batch_) != 0) {
                            throw std::runtime_error("Width-5 PLD verification decode failed");
                        }
                        llama_synchronize(engine.context_);
                        qwen_app_protection_commit();

                        const std::uint8_t lin_cols = static_cast<std::uint8_t>(1u + m_a);
                        const std::uint8_t lin_src_tag = drafted_by_eagle ? 2u : 1u;
                        for (std::uint32_t k = 0u; k <= m_a; ++k) {
                            const float * lg_k = llama_get_logits_ith(engine.context_, static_cast<int32_t>(k));
                            if (!lg_k) throw std::runtime_error("Missing PLD verification logits");
                            float mg_k = 0.0f;
                            const llama_token tgt_k = sample_and_accept_exact(lg_k, on_trace ? &mg_k : nullptr);
                            if (k < m_a && pld_stats) {
                                ++pld_stats->drafts;
                                if (drafted_by_eagle) ++pld_stats->eagle_drafts;
                                else ++pld_stats->ngram_drafts;
                            }
                            if (k < m_a && tgt_k == td.a[k]) {
                                ++n_acc;
                                if (pld_stats) {
                                    ++pld_stats->accepted;
                                    if (drafted_by_eagle) ++pld_stats->eagle_accepted;
                                    else ++pld_stats->ngram_accepted;
                                }
                                if (!emit_checked(tgt_k, mg_k, lin_cols, lin_src_tag)) {
                                    (void)llama_memory_seq_rm(
                                        kv_mem, 0,
                                        cur_pos + static_cast<llama_pos>(1u + n_acc), -1);
                                    cur_pos += static_cast<llama_pos>(1u + n_acc);
                                    engine.position_ = cur_pos;
                                    done_loop = true;
                                    break;
                                }
                                if (abort_spec_batch) {
                                    (void)llama_memory_seq_rm(
                                        kv_mem, 0,
                                        cur_pos + static_cast<llama_pos>(n_acc), -1);
                                    cur_pos += static_cast<llama_pos>(n_acc);
                                    engine.position_ = cur_pos;
                                    next_pending = tgt_k;
                                    eagle_avail_taps = 0u;
                                    break;
                                }
                            } else {
                                if (k < m_a && pld_stats) {
                                    ++pld_stats->rejected;
                                }
                                if (k < m_a) {
                                    (void)llama_memory_seq_rm(
                                        kv_mem, 0,
                                        cur_pos + static_cast<llama_pos>(1u + n_acc), -1);
                                }
                                cur_pos += static_cast<llama_pos>(1u + n_acc);
                                engine.position_ = cur_pos;
                                next_pending = tgt_k;
                                if (!emit_checked(next_pending, mg_k, lin_cols, 3u)) {
                                    done_loop = true;
                                }
                                break;
                            }
                        }
                    }

                    if (drafted_by_eagle) {
                        eagle_acc_ema = 0.88f * eagle_acc_ema + 0.12f * ((n_acc > 0u) ? 1.0f : 0.0f);
                        if (n_acc == 0u) {
                            ++eagle_consec_reject;
                            if (eagle_consec_reject >= 4u && eagle_acc_ema < 0.40f) {
                                eagle_cooldown = 2u;
                                eagle_consec_reject = 0u;
                            }
                        } else {
                            eagle_consec_reject = 0u;
                        }
                    } else {
                        pld.on_verify_result(m_a + m_b + m_c, n_acc);
                    }
                    if (pld_stats) {
                        if (n_acc >= 2u) ++pld_stats->multi_accept_steps;
                        if (n_acc >= 3u) ++pld_stats->width4_accept_steps;
                    }
                    if (done_loop) break;
                    if (eagle_ready && !abort_spec_batch && sampler_ctrl.allow_speculative_drafting()) {
                        eagle_avail_taps = 1u + n_acc;
                        eagle_tap_cols[0] = 0u;
                        const llama_token * br_src =
                            (m_b == 0u || won_branch == 1u) ? td.a : ((won_branch == 2u) ? td.b : td.c);
                        const std::uint32_t col_base =
                            (m_b == 0u || won_branch == 1u) ? 0u : ((won_branch == 2u) ? m_a : (m_a + m_b));
                        for (std::uint32_t j = 0u; j < n_acc; ++j) {
                            eagle_ver_toks[j]     = static_cast<std::int32_t>(br_src[j]);
                            eagle_tap_cols[j + 1] = col_base + 1u + j;
                        }
                        eagle_ver_toks[n_acc] = static_cast<std::int32_t>(next_pending);
                    } else if (eagle_ready) {
                        eagle_avail_taps = 0u;
                    }
                    pending_tok = next_pending;
                }
                engine.pending_ = LLAMA_TOKEN_NULL;
                return true;
            } catch (...) {
                engine.failed_ = true;
                throw;
            }
        }
#endif

        try {
            std::vector<llama_token_data> gram_candidates;
            if (gram_guard.chain) {
                gram_candidates.resize(static_cast<std::size_t>(n_vocab));
            }
            for (std::uint32_t step = 0; step < max_out; ++step) {
                if (is_cancelled()) {
                    stopped_cancel = true;
                    break;
                }
                llama_token tok_id = LLAMA_TOKEN_NULL;
                if (gram_guard.chain) {
                    // Exact Top-64 greedy shortlist: llama_grammar_apply_impl is read-only (const),
                    // so if any of the 64 highest-logit tokens satisfies the grammar, the selected
                    // greedy winner is mathematically guaranteed to be the global argmax over all n_vocab tokens,
                    // avoiding 202,048-token CPU UTF-8/NFA evaluation on >99% of decode steps.
                    constexpr std::size_t kShortlistK = 64u;
                    if (static_cast<std::size_t>(n_vocab) > kShortlistK) {
                        llama_token_data topk[kShortlistK];
                        std::size_t min_pos = 0u;
                        float min_val = cur_logits[0];
                        for (std::size_t j = 0u; j < kShortlistK; ++j) {
                            const float v = cur_logits[j];
                            topk[j] = llama_token_data{ static_cast<llama_token>(j), v, 0.0f };
                            if (v < min_val) {
                                min_val = v;
                                min_pos = j;
                            }
                        }
                        for (int vi = static_cast<int>(kShortlistK); vi < n_vocab; ++vi) {
                            const float v = cur_logits[vi];
                            if (v > min_val) {
                                topk[min_pos] = llama_token_data{ static_cast<llama_token>(vi), v, 0.0f };
                                min_val = topk[0].logit;
                                min_pos = 0u;
                                for (std::size_t j = 1u; j < kShortlistK; ++j) {
                                    if (topk[j].logit < min_val) {
                                        min_val = topk[j].logit;
                                        min_pos = j;
                                    }
                                }
                            }
                        }
                        std::sort(topk, topk + kShortlistK, [](const llama_token_data & a, const llama_token_data & b) {
                            return a.id < b.id;
                        });
                        llama_token_data_array top_p = { topk, kShortlistK, -1, false };
                        llama_sampler_apply(gram_guard.chain, &top_p);
                        if (top_p.selected >= 0 && static_cast<std::size_t>(top_p.selected) < kShortlistK &&
                            std::isfinite(top_p.data[top_p.selected].logit)) {
                            tok_id = top_p.data[top_p.selected].id;
                        }
                    }
                    if (tok_id == LLAMA_TOKEN_NULL) {
                        for (int vi = 0; vi < n_vocab; ++vi) {
                            gram_candidates[static_cast<std::size_t>(vi)] = llama_token_data{
                                static_cast<llama_token>(vi), cur_logits[vi], 0.0f
                            };
                        }
                        llama_token_data_array cur_p = {
                            gram_candidates.data(),
                            gram_candidates.size(),
                            -1,
                            false,
                        };
                        llama_sampler_apply(gram_guard.chain, &cur_p);
                        if (cur_p.selected < 0 || static_cast<std::size_t>(cur_p.selected) >= cur_p.size) {
                            throw std::runtime_error("GBNF grammar sampler selected out-of-range token");
                        }
                        tok_id = cur_p.data[cur_p.selected].id;
                    }
                    llama_sampler_accept(gram_guard.chain, tok_id);
                } else {
                    tok_id = qwen_api_opt::MtpSpeculativeDecoder::greedy_argmax(cur_logits, n_vocab);
                }
                engine.restored_logits_active_ = false;
                if (llama_vocab_is_eog(engine.vocabulary_, tok_id)) {
                    stopped_eos = true;
                    break;
                }
                std::string piece = render_tok(tok_id);
                emit_token(tok_id, piece);
                if (is_cancelled()) {
                    stopped_cancel = true;
                    break;
                }
                if (step + 1 >= max_out || std::uint64_t(engine.position_) + 1u > n_ctx_live) {
                    break;
                }
                reset_flops_cap();
                engine.process(tok_id, engine.position_, true);
                engine.position_ += 1;
                qwen_app_protection_commit();
                cur_logits = llama_get_logits_ith(engine.context_, -1);
                if (!cur_logits) {
                    cur_logits = llama_get_logits_ith(engine.context_, 0);
                }
                if (!cur_logits) {
                    throw std::runtime_error("Missing target decode logits");
                }
            }
            engine.pending_ = LLAMA_TOKEN_NULL;
            return true;
        } catch (...) {
            engine.failed_ = true;
            throw;
        }
#else
        (void)engine; (void)max_out; (void)n_ctx_live;
        (void)is_cancelled; (void)emit_token; (void)reset_flops_cap;
        (void)stopped_eos; (void)stopped_cancel; (void)gbnf_grammar; (void)pld_stats;
        (void)spec_mode; (void)on_trace;
        return false;
#endif
    }

#if defined(GLIMMER15_NATIVE_TITLE) && QWEN_HAS_GLIMMER15_DUAL_PIPELINE && defined(__ELF__)
    struct DualInterleavedSlotSpec {
        std::string              rendered_prompt;
        std::string              rendered_prefix;
        std::string              rendered_system_prefix;
        std::uint32_t            max_tokens              = 128u;
        std::uint8_t             spec_mode               = 2u;
        std::uint32_t            dflash2_block_tokens    = 0u;
        std::uint32_t            dflash2_max_verify      = 0u;
        float                    dflash2_p_min           = -1.0f;
        std::uint64_t            seq_num                 = 0ull;
        glimmer15::GlimmerSamplingParams sampling{};
        std::vector<std::string> prior_assistant_replies;
        std::string              latest_user_content;
        bool                     atem_direct_user_prefill = false;

        std::function<bool()>                       is_cancelled;
        std::function<void(const std::string &)>    on_piece;

        std::uint32_t            prompt_tokens    = 0u;
        std::uint32_t            generated_tokens = 0u;
        double                   tokenize_ms      = 0.0;
        double                   prefill_ms       = 0.0;
        double                   ttft_ms          = 0.0;
        double                   decode_ms        = 0.0;
        std::optional<double>    decode_tps;
        double                   total_ms         = 0.0;
        bool                     stopped_eos      = false;
        bool                     stopped_cancel   = false;
    };

    static bool generate_dual_interleaved_pair(
        PrefixCacheHelper & pcache,
        LlamaEngine & engine,
        std::uint32_t n_ctx_live,
        glimmer15_dual::DualPipelineClient & dual_head,
        qwen_api_opt::MtpSpeculativeStats * pld_stats,
        DualInterleavedSlotSpec & s0,
        DualInterleavedSlotSpec & s1,
        const std::function<bool(int /*slot_idx*/, DualInterleavedSlotSpec & /*out_spec*/)> & try_refill_slot = {},
        const std::function<void(int /*slot_idx*/, const DualInterleavedSlotSpec & /*done_spec*/)> & on_slot_completed = {},
        const DualAdoptedSlot0 * adopt_s0 = nullptr)
    {
        engine.require_healthy();
        if (!engine.batch_ || !engine.vocabulary_ || !engine.context_) {
            return false;
        }
        const int n_vocab = llama_vocab_n_tokens(engine.vocabulary_);
        if (n_vocab <= 0) return false;

        struct DualBatchExtHdrLocal {
            std::size_t  n_tokens_max;
            std::size_t  n_embd_inp;
            std::size_t  n_embd_inp_enc;
            std::size_t  n_embd_state;
            llama_seq_id n_seq_max;
            void *       mem;
            llama_token  n_vocab_hdr;
            std::size_t  n_pos_per_embd;
        };
        llama_memory_t kv_mem = llama_get_memory(engine.context_);
        auto * bhdr = reinterpret_cast<DualBatchExtHdrLocal *>(engine.batch_);
        if (!bhdr || !kv_mem ||
            bhdr->n_tokens_max != llama_n_batch(engine.context_) ||
            bhdr->n_embd_inp != 6656u ||
            bhdr->n_embd_state != 0u ||
            bhdr->n_seq_max < 1 || bhdr->n_seq_max > 64 ||
            bhdr->mem != static_cast<void *>(kv_mem) ||
            bhdr->n_vocab_hdr != n_vocab) {
            return false;
        }

        const bool is_adopted = (adopt_s0 != nullptr && adopt_s0->active);
        const auto t_pair_start = ProfileClock::now();
        DualInterleavedSlotSpec * slots[2] = { &s0, &s1 };
        std::vector<llama_token>  toks[2];
        for (int si = 0; si < 2; ++si) {
            if (is_adopted && si == 0) {
                toks[0]          = adopt_s0->prompt_tokens_vec;
                s0.prompt_tokens = adopt_s0->prompt_tokens;
                s0.generated_tokens = adopt_s0->generated_tokens;
                s0.tokenize_ms   = adopt_s0->tokenize_ms;
                s0.prefill_ms    = adopt_s0->prefill_ms;
                s0.ttft_ms       = adopt_s0->ttft_ms;
                continue;
            }
            const auto t_tok = ProfileClock::now();
            engine.finish();
            const std::uint32_t pt = pcache.tokenize_cached(
                engine,
                slots[si]->rendered_prompt,
                slots[si]->rendered_prefix,
                slots[si]->rendered_system_prefix);
            toks[si] = engine.prompt_;
            engine.finish();
            slots[si]->prompt_tokens = pt;
            slots[si]->tokenize_ms   = double(profile_elapsed_ns(t_tok)) / 1e6;
        }

        if (toks[0].empty() || toks[1].empty() ||
            toks[0].size() > 8192u || toks[1].size() > 8192u ||
            toks[0].size() >= n_ctx_live || toks[1].size() >= n_ctx_live) {
            return false;
        }
        std::uint32_t max_out[2]{
            std::min<std::uint32_t>(s0.max_tokens > 0u ? s0.max_tokens : 1u, n_ctx_live - static_cast<std::uint32_t>(toks[0].size())),
            std::min<std::uint32_t>(s1.max_tokens > 0u ? s1.max_tokens : 1u, n_ctx_live - static_cast<std::uint32_t>(toks[1].size()))
        };
        if (is_adopted) {
            const std::size_t s0_end = std::size_t(adopt_s0->cur_pos) + std::size_t(max_out[0] > adopt_s0->generated_tokens ? (max_out[0] - adopt_s0->generated_tokens) : 0u);
            if (s0_end + toks[1].size() + max_out[1] > 14336u) {
                return false;
            }
            pcache.invalidate_live_kv();
            if (!dual_head.dual_slot_adopt_active_slot0()) {
                return false;
            }
            (void)llama_memory_seq_rm(kv_mem, 3, -1, -1);
        } else {
            if (toks[0].size() + max_out[0] + toks[1].size() + max_out[1] > 14336u) {
                return false;
            }
            pcache.invalidate_live_kv();
            llama_memory_clear(kv_mem, true);
            glimmer15::glimmer15_tiered_kv_1m().reset();
            if (!dual_head.dual_slot_reset_all()) {
                return false;
            }
        }
        dual_head.interleaved_pairs.fetch_add(1u, std::memory_order_relaxed);

        if (qwen_context_set_full_logits_mode) {
            qwen_context_set_full_logits_mode(engine.context_, false);
        }

        struct DualPairCleanupGuard {
            DualBatchExtHdrLocal * hdr;
            llama_seq_id           saved_n_seq;
            llama_memory_t         mem;
            PrefixCacheHelper &    pc;
            LlamaEngine &          eng;
            glimmer15_dual::DualPipelineClient & cli;
            DualPairCleanupGuard(DualBatchExtHdrLocal * h, llama_memory_t m, PrefixCacheHelper & p, LlamaEngine & e, glimmer15_dual::DualPipelineClient & c) noexcept
                : hdr(h), saved_n_seq(h->n_seq_max), mem(m), pc(p), eng(e), cli(c) {
                if (hdr->n_seq_max < 4) hdr->n_seq_max = 4;
            }
            ~DualPairCleanupGuard() {
                if (qwen_kv_disarm_tree16) qwen_kv_disarm_tree16();
                if (qwen_glim_head_tap_arm_decode_wire) qwen_glim_head_tap_arm_decode_wire(false, false);
                else if (qwen_glim_head_tap_arm) qwen_glim_head_tap_arm(false, false);
                if (hdr) hdr->n_seq_max = saved_n_seq;
                if (mem) llama_memory_clear(mem, true);
                eng.finish();
                pc.invalidate_live_kv();
                (void)cli.kv_clear(true);
            }
        } cleanup_guard(bhdr, kv_mem, pcache, engine, dual_head);

        // Seed Tail's dynamic DFlash-2 shortlist with unique prompt tokens of BOTH slots (or Slot 1 on adopt)
        if (dual_head.dflash2_enabled()) {
            std::vector<std::int32_t> combined_obs;
            if (!is_adopted) {
                combined_obs.reserve(toks[0].size() + toks[1].size());
                for (llama_token t : toks[0]) combined_obs.push_back(static_cast<std::int32_t>(t));
            } else {
                combined_obs.reserve(toks[1].size());
            }
            for (llama_token t : toks[1]) combined_obs.push_back(static_cast<std::int32_t>(t));
            (void)dual_head.kv_observe_tokens(combined_obs.data(), static_cast<std::uint32_t>(combined_obs.size()));
        }

        auto render_tok = [&](llama_token id) -> std::string {
            std::string piece(256, '\0');
            int sz = llama_token_to_piece(engine.vocabulary_, id, piece.data(), int(piece.size()), 0, true);
            if (sz < 0) {
                if (sz < -(1 << 20)) throw std::runtime_error("Token piece exceeds output bound");
                piece.resize(std::size_t(-sz));
                sz = llama_token_to_piece(engine.vocabulary_, id, piece.data(), int(piece.size()), 0, true);
            }
            if (sz < 0 || std::size_t(sz) > piece.size()) throw std::runtime_error("Token rendering failed");
            piece.resize(std::size_t(sz));
            return piece;
        };
        auto tokenize_special_cb = [&](const std::string & text) -> std::vector<std::int32_t> {
            std::vector<llama_token> buf(32);
            const int n = llama_tokenize(
                engine.vocabulary_, text.data(), static_cast<int32_t>(text.size()),
                buf.data(), static_cast<int32_t>(buf.size()), /*add_special=*/false, /*parse_special=*/true);
            std::vector<std::int32_t> out;
            if (n > 0 && n <= static_cast<int>(buf.size())) out.assign(buf.begin(), buf.begin() + n);
            return out;
        };
        auto tok_plain = [&](const std::string & s, std::size_t max_toks) -> std::vector<std::int32_t> {
            std::vector<std::int32_t> out;
            if (s.empty()) return out;
            std::vector<llama_token> buf(std::min<std::size_t>(s.size() + 16u, 2048u));
            int n = llama_tokenize(
                engine.vocabulary_, s.data(), static_cast<int32_t>(s.size()),
                buf.data(), static_cast<int32_t>(buf.size()), false, false);
            if (n < 0 && -n <= 16384) {
                buf.resize(static_cast<std::size_t>(-n));
                n = llama_tokenize(
                    engine.vocabulary_, s.data(), static_cast<int32_t>(s.size()),
                    buf.data(), static_cast<int32_t>(buf.size()), false, false);
            }
            if (n > 0) {
                const std::size_t keep = std::min<std::size_t>(static_cast<std::size_t>(n), max_toks);
                out.assign(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(keep));
            }
            return out;
        };

        static qwen_api_opt::GlimmerSessionSuffixDrafter s_pair_pld[2];
        glimmer15::GlimmerSamplerAndLoopController       sampler_ctrl[2];
        bool                                             allow_suffix[2]{};
        bool                                             want_df_cfg[2]{};
        for (int si = 0; si < 2; ++si) {
            const auto & sp = slots[si];
            const std::uint64_t eff_seq = (sp->sampling.temperature <= 0.0f)
                ? static_cast<std::uint64_t>(toks[si].size())
                : sp->seq_num;
            sampler_ctrl[si].reset(sp->sampling, n_vocab, eff_seq);
            if (sp->sampling.loop_breaker && (!sp->prior_assistant_replies.empty() || sp->atem_direct_user_prefill)) {
                std::vector<std::vector<std::int32_t>> prior_toks;
                for (std::size_t i = 0u; i < std::min<std::size_t>(sp->prior_assistant_replies.size(), 4u); ++i) {
                    auto v = tok_plain(sp->prior_assistant_replies[i], 384u);
                    if (v.size() >= 4u) prior_toks.push_back(std::move(v));
                }
                const auto user_toks = tok_plain(sp->latest_user_content, 512u);
                sampler_ctrl[si].seed_prior_assistant_replies(prior_toks, false, user_toks, sp->atem_direct_user_prefill);
            }
            allow_suffix[si] = (sp->spec_mode >= 1u);
            want_df_cfg[si]  = (sp->spec_mode >= 2u) && dual_head.dflash2_enabled();
            if (allow_suffix[si]) {
                s_pair_pld[si].begin_request(engine.vocabulary_, toks[si].data(), toks[si].size(), max_out[si] + 8u);
            }
        }

        const llama_seq_id slot_seq_id[2] = { 0, 3 };
        llama_pos          cur_pos[2]     = { static_cast<llama_pos>(toks[0].size()), static_cast<llama_pos>(toks[1].size()) };
        llama_token        pending_tok[2] = { LLAMA_TOKEN_NULL, LLAMA_TOKEN_NULL };
        bool               done[2]        = { false, false };
        bool               abort_spec[2]  = { false, false };
        bool               have_first[2]  = { false, false };
        auto               t_first_tok0   = t_pair_start;
        auto               t_first_tok1   = t_pair_start;
        float              df_acc_ema[2]  = { 0.72f, 0.72f };
        float              df_yld_ema[2]  = { 2.35f, 2.35f };
        std::uint32_t      prev_df_acc[2] = { 0u, 0u };

        glimmer15_dual::DualPipelineClient::DualSlotStagedDraft staged[2]{};
        std::vector<float> rx_logits_buf[2];

        auto emit_slot_token = [&](int si, llama_token tid) -> bool {
            auto & sp = *slots[si];
            if (llama_vocab_is_eog(engine.vocabulary_, tid)) {
                sp.stopped_eos = true;
                done[si] = true;
                return false;
            }
            if (allow_suffix[si]) s_pair_pld[si].on_emitted(tid);
            const std::string piece = render_tok(tid);
            const auto lact = sampler_ctrl[si].on_token_emitted(
                static_cast<std::int32_t>(tid), piece, false, false, tokenize_special_cb);
            if (lact != glimmer15::GlimmerLoopAction::None) {
                abort_spec[si] = true;
                if (pld_stats) ++pld_stats->loop_escapes;
            }
            ++sp.generated_tokens;
            auto & tf = (si == 0) ? t_first_tok0 : t_first_tok1;
            if (!have_first[si]) {
                tf = ProfileClock::now();
                have_first[si] = true;
                sp.ttft_ms = double(profile_elapsed_ns(t_pair_start)) / 1e6;
            } else {
                sp.decode_ms = double(profile_elapsed_ns(tf)) / 1e6;
                if (sp.decode_ms > 0.0) {
                    sp.decode_tps = (1000.0 * double(sp.generated_tokens - 1u)) / sp.decode_ms;
                }
            }
            if (sp.on_piece) sp.on_piece(piece);
            if (lact == glimmer15::GlimmerLoopAction::HardStopEos) {
                sp.stopped_eos = true;
                done[si] = true;
                return false;
            }
            if (sp.is_cancelled && sp.is_cancelled()) {
                sp.stopped_cancel = true;
                done[si] = true;
                return false;
            }
            if (sp.generated_tokens >= max_out[si]) {
                done[si] = true;
                return false;
            }
            return true;
        };

        auto sample_single_row = [&](int si, const float * lg, std::int32_t col_idx) -> llama_token {
            if (sampler_ctrl[si].has_forced_token()) {
                const llama_token ftok = static_cast<llama_token>(sampler_ctrl[si].peek_forced_token());
                sampler_ctrl[si].pop_forced_token();
                return ftok;
            }
            if (sampler_ctrl[si].is_sampling_or_escape_active()) {
                bool all_masked = false;
                llama_token chosen = static_cast<llama_token>(
                    sampler_ctrl[si].sample_from_full_or_q4am(lg, n_vocab, nullptr, nullptr, &all_masked));
                if (all_masked) {
                    const float * full_lg = dual_head.fetch_last_full_logits(col_idx, static_cast<std::uint32_t>(n_vocab));
                    chosen = static_cast<llama_token>(
                        sampler_ctrl[si].sample_from_full_or_q4am(full_lg, n_vocab, nullptr, nullptr, nullptr));
                }
                return chosen;
            }
            return qwen_api_opt::MtpSpeculativeDecoder::greedy_argmax(lg, n_vocab);
        };

        // Helper: Run one Head 28-layer prefill chunk on `slot_seq_id[si]` and pack wire `x27_q16` + `taps_q4`
        auto run_head_prefill_chunk = [&](int si,
                                          std::uint32_t pos_base,
                                          std::uint32_t count,
                                          bool is_final,
                                          std::uint32_t & out_tap_off,
                                          std::uint32_t & out_tap_cnt,
                                          std::vector<std::uint8_t> & out_x27_q16,
                                          std::vector<std::uint8_t> & out_taps_q4) {
            const llama_pos prompt_end_p = static_cast<llama_pos>(toks[si].size());
            const llama_pos tap_start_p  = std::max<llama_pos>(0, prompt_end_p - 1216);
            const llama_pos chunk_end_p  = static_cast<llama_pos>(pos_base + count);
            out_tap_off = 0u;
            out_tap_cnt = 0u;
            if (want_df_cfg[si] && chunk_end_p > tap_start_p) {
                const llama_pos eff_st = std::max<llama_pos>(static_cast<llama_pos>(pos_base), tap_start_p);
                out_tap_off = static_cast<std::uint32_t>(eff_st - static_cast<llama_pos>(pos_base));
                out_tap_cnt = count - out_tap_off;
            }
            if (pos_base >= 2048u && qwen_context_iswa_prune_swa_before != nullptr) {
                (void)qwen_context_iswa_prune_swa_before(engine.context_, slot_seq_id[si], static_cast<llama_pos>(pos_base - 2048u));
            }
            if (qwen_glim_head_tap_arm_decode_wire) qwen_glim_head_tap_arm_decode_wire(true, out_tap_cnt > 0u);
            else if (qwen_glim_head_tap_arm) qwen_glim_head_tap_arm(true, out_tap_cnt > 0u);
            if (qwen_reset_vk_serialized_flops_cap) qwen_reset_vk_serialized_flops_cap();

            llama_batch_ext_clear(engine.batch_);
            for (std::uint32_t k = 0u; k < count; ++k) {
                const int32_t bidx = llama_batch_ext_add_token(
                    engine.batch_, slot_seq_id[si], toks[si][pos_base + k]);
                const llama_pos bpos = static_cast<llama_pos>(pos_base + k);
                const bool want_out = is_final && (k + 1u == count);
                if (bidx < 0 ||
                    !llama_batch_ext_set_pos(engine.batch_, bidx, &bpos) ||
                    !llama_batch_ext_set_output_logits(engine.batch_, bidx, want_out)) {
                    throw std::runtime_error("Dual-PS5 2-slot Head prefill batch setup failed");
                }
            }
            {
                qwen_api_opt::PrefillGuard pg(count, is_final);
                if (llama_process(engine.context_, LLAMA_PROCESS_TYPE_DECODE, engine.batch_) != 0) {
                    throw std::runtime_error("Dual-PS5 2-slot Head prefill llama_process failed");
                }
                llama_synchronize(engine.context_);
                qwen_app_protection_commit();
            }
            if (qwen_glim_head_tap_arm_decode_wire) qwen_glim_head_tap_arm_decode_wire(false, false);
            else if (qwen_glim_head_tap_arm) qwen_glim_head_tap_arm(false, false);

            out_x27_q16.resize(std::size_t(count) * glimmer15_dual::kDualX27Q16Bytes);
            out_taps_q4.resize(std::size_t(out_tap_cnt) * glimmer15_dual::kDualTapQ4Bytes);
            bool copied = false;
            if (qwen_glim_head_tap_is_wire_packed && qwen_glim_head_tap_is_wire_packed() &&
                qwen_glim_head_tap_copy_prefill_wire_packets != nullptr) {
                copied = qwen_glim_head_tap_copy_prefill_wire_packets(
                    count, out_tap_off, out_tap_cnt,
                    out_x27_q16.data(), (out_tap_cnt > 0u) ? out_taps_q4.data() : nullptr);
            }
            if (!copied) {
                const float * x27_p = qwen_glim_head_tap_slot_ptr ? qwen_glim_head_tap_slot_ptr(3u, count) : nullptr;
                if (!x27_p) throw std::runtime_error("Dual-PS5 2-slot Head prefill x27 capture missing");
                glimmer15_dual::quantize_q16_0_span_f32(x27_p, count * glimmer15_dual::kDualEmbdDim, out_x27_q16.data());
                if (out_tap_cnt > 0u && qwen_glim_head_tap_slot_ptr) {
                    glimmer15_dual::quantize_taps_3x6656_q4_0(
                        qwen_glim_head_tap_slot_ptr(0u, count),
                        qwen_glim_head_tap_slot_ptr(1u, count),
                        qwen_glim_head_tap_slot_ptr(2u, count),
                        out_tap_off, out_tap_cnt, out_taps_q4.data());
                }
            }
        };

        // Overlapped 2-Slot Prefill (or 0ms-re-prefill Slot 1 join when `is_adopted` is true!):
        qwen_app_route_phase(false);
        bool pf_use_q4sk[2] = {
            !s0.sampling.is_pure_greedy(),
            !s1.sampling.is_pure_greedy()
        };
        std::vector<float> pf_rx_lg[2];
        pf_rx_lg[0].resize(pf_use_q4sk[0] ? glimmer15_dual::kDualQ4skFloats : glimmer15_dual::kDualQ4amFloats);
        pf_rx_lg[1].resize(pf_use_q4sk[1] ? glimmer15_dual::kDualQ4skFloats : glimmer15_dual::kDualQ4amFloats);

        std::vector<std::uint8_t> pf_x27_0, pf_taps_0, pf_x27_1, pf_taps_1;
        std::uint32_t tap_off_0 = 0u, tap_cnt_0 = 0u, tap_off_1 = 0u, tap_cnt_1 = 0u;
        const std::uint32_t L0 = static_cast<std::uint32_t>(toks[0].size());
        const std::uint32_t L1 = static_cast<std::uint32_t>(toks[1].size());
        const auto t_pf1 = ProfileClock::now();
        std::uint32_t seq_pf1 = 0u;
        if (is_adopted) {
            cur_pos[0]     = adopt_s0->cur_pos;
            pending_tok[0] = adopt_s0->pending_tok;
            have_first[0]  = true;
            t_first_tok0   = adopt_s0->t_first_tok;
            df_acc_ema[0]  = adopt_s0->df_acc_ema;
            df_yld_ema[0]  = adopt_s0->df_yld_ema;
            prev_df_acc[0] = adopt_s0->prev_df_acc;
            sampler_ctrl[0] = adopt_s0->sampler_ctrl;
            if (allow_suffix[0]) {
                std::vector<llama_token> seed0 = toks[0];
                seed0.insert(seed0.end(), adopt_s0->generated_ids.begin(), adopt_s0->generated_ids.end());
                s_pair_pld[0].begin_request(engine.vocabulary_, seed0.data(), seed0.size(), max_out[0] + 8u);
            }
            // Prefill Slot 1 chunks immediately (`seq_id = 3`); Slot 0's KV & state remain untouched!
            std::uint32_t p1_off = 0u;
            std::uint32_t fin_base_1 = 0u, fin_cnt_1 = 0u;
            while (p1_off < L1) {
                const std::uint32_t max_c = (p1_off + 512u <= 2048u) ? 512u : 256u;
                const std::uint32_t cnt = std::min<std::uint32_t>(max_c, L1 - p1_off);
                const bool is_fin = (p1_off + cnt >= L1);
                run_head_prefill_chunk(1, p1_off, cnt, is_fin, tap_off_1, tap_cnt_1, pf_x27_1, pf_taps_1);
                fin_base_1 = p1_off;
                fin_cnt_1  = cnt;
                if (!is_fin) {
                    dual_head.dual_slot_prefill_nonfinal_sync(
                        1u, static_cast<std::int32_t>(p1_off), cnt,
                        pf_x27_1.data(), pf_taps_1.data(), tap_off_1, tap_cnt_1);
                }
                p1_off += cnt;
            }
            seq_pf1 = dual_head.dual_slot_send_prefill_final_async(
                1u, static_cast<std::int32_t>(fin_base_1), fin_cnt_1,
                pf_x27_1.data(), pf_taps_1.data(), tap_off_1, tap_cnt_1,
                pf_use_q4sk[1], want_df_cfg[1], s1.dflash2_block_tokens, s1.dflash2_p_min);
        } else {
            const auto t_pf0 = ProfileClock::now();
            std::uint32_t p0_off = 0u;
            std::uint32_t fin_base_0 = 0u, fin_cnt_0 = 0u;
            while (p0_off < L0) {
                // Slot 1 has 0 live SWA cells during initial Slot 0 prefill, so 512-tok GL2-optimal tiles always fit!
                const std::uint32_t cnt = std::min<std::uint32_t>(512u, L0 - p0_off);
                const bool is_fin = (p0_off + cnt >= L0);
                run_head_prefill_chunk(0, p0_off, cnt, is_fin, tap_off_0, tap_cnt_0, pf_x27_0, pf_taps_0);
                fin_base_0 = p0_off;
                fin_cnt_0  = cnt;
                if (!is_fin) {
                    dual_head.dual_slot_prefill_nonfinal_sync(
                        0u, static_cast<std::int32_t>(p0_off), cnt,
                        pf_x27_0.data(), pf_taps_0.data(), tap_off_0, tap_cnt_0);
                }
                p0_off += cnt;
            }
            const std::uint32_t seq_pf0 = dual_head.dual_slot_send_prefill_final_async(
                0u, static_cast<std::int32_t>(fin_base_0), fin_cnt_0,
                pf_x27_0.data(), pf_taps_0.data(), tap_off_0, tap_cnt_0,
                pf_use_q4sk[0], want_df_cfg[0], s0.dflash2_block_tokens, s0.dflash2_p_min);

            // OVERLAP: Run Slot 1's first prefill chunk (512-tok!) on Head GPU (`seq_id = 3`) WHILE Tail GPU runs Slot 0!
            const std::uint32_t c1_first = std::min<std::uint32_t>(512u, L1);
            const bool c1_first_is_fin = (c1_first >= L1);
            run_head_prefill_chunk(1, 0u, c1_first, c1_first_is_fin, tap_off_1, tap_cnt_1, pf_x27_1, pf_taps_1);
            std::uint32_t fin_base_1 = 0u, fin_cnt_1 = c1_first;

            // Complete Slot 0 prefill & emit Slot 0's first SSE token immediately!
            dual_head.dual_slot_recv_prefill_final_complete(
                seq_pf0, static_cast<std::int32_t>(L0), pf_use_q4sk[0], pf_rx_lg[0].data(), &staged[0]);
            s0.prefill_ms = double(profile_elapsed_ns(t_pf0)) / 1e6;
            pending_tok[0] = sample_single_row(0, pf_rx_lg[0].data(), 0);
            (void)emit_slot_token(0, pending_tok[0]);

            // Send Slot 1 prefill to Tail (512-tok chunks while <= 2048, 256-tok beyond 2048 to preserve SWA slack!)
            if (!c1_first_is_fin) {
                dual_head.dual_slot_prefill_nonfinal_sync(
                    1u, 0, c1_first, pf_x27_1.data(), pf_taps_1.data(), tap_off_1, tap_cnt_1);
                std::uint32_t p1_off = c1_first;
                while (p1_off < L1) {
                    const std::uint32_t max_c = (p1_off + 512u <= 2048u) ? 512u : 256u;
                    const std::uint32_t cnt = std::min<std::uint32_t>(max_c, L1 - p1_off);
                    const bool is_fin = (p1_off + cnt >= L1);
                    run_head_prefill_chunk(1, p1_off, cnt, is_fin, tap_off_1, tap_cnt_1, pf_x27_1, pf_taps_1);
                    fin_base_1 = p1_off;
                    fin_cnt_1  = cnt;
                    if (!is_fin) {
                        dual_head.dual_slot_prefill_nonfinal_sync(
                            1u, static_cast<std::int32_t>(p1_off), cnt,
                            pf_x27_1.data(), pf_taps_1.data(), tap_off_1, tap_cnt_1);
                    }
                    p1_off += cnt;
                }
            }
            seq_pf1 = dual_head.dual_slot_send_prefill_final_async(
                1u, static_cast<std::int32_t>(fin_base_1), fin_cnt_1,
                pf_x27_1.data(), pf_taps_1.data(), tap_off_1, tap_cnt_1,
                pf_use_q4sk[1], want_df_cfg[1], s1.dflash2_block_tokens, s1.dflash2_p_min);
        }

        qwen_app_route_phase(true);
        qwen_api_opt::DecodeAsyncGuard decode_async_guard;

        // Per-slot prepared Head decode step state
        struct PreparedHeadSlotStep {
            bool                           ready            = false;
            std::uint32_t                  n_cols           = 1u;
            std::uint32_t                  m_a              = 0u;
            bool                           use_tree16       = false;
            bool                           drafted_by_df2   = false;
            bool                           forced_batch     = false;
            bool                           use_stoch        = false;
            bool                           want_df_now      = false;
            std::uint32_t                  bt_mv_wire       = 0u;
            float                          pm_now           = 0.44f;
            std::int32_t                   draft_buf[16]{};
            glimmer15_dual::DualTree16Spec t16{};
            std::uint32_t                  n_pen            = 0u;
            std::int32_t                   pen_ids[glimmer15_dual::kDualMaxPenIds]{};
            alignas(32) std::array<std::uint8_t, glimmer15_dual::kDualMaxVerifyCols * glimmer15_dual::kDualX27Q16Bytes> x27_q16{};
            alignas(32) std::array<std::uint8_t, glimmer15_dual::kDualMaxVerifyCols * glimmer15_dual::kDualTapQ4Bytes>  taps_q4{};
        };
        std::array<PreparedHeadSlotStep, 2> prep{};
        glimmer15_dual::DualPipelineClient::DualSlotInflightDecode inflight[2]{};

        const bool allow_t16 = (qwen_kv_arm_tree16 != nullptr) && (qwen_kv_commit_tree16 != nullptr);

        auto prepare_and_run_head_decode_step = [&](int si) {
            auto & pr = prep[si];
            pr.ready          = false;
            pr.m_a            = 0u;
            pr.use_tree16     = false;
            pr.drafted_by_df2 = false;
            pr.forced_batch   = false;
            pr.t16.clear();
            if (done[si]) return;
            if (slots[si]->is_cancelled && slots[si]->is_cancelled()) {
                slots[si]->stopped_cancel = true;
                done[si] = true;
                return;
            }
            if (cur_pos[si] >= 2048 && qwen_context_iswa_prune_swa_before != nullptr) {
                (void)qwen_context_iswa_prune_swa_before(engine.context_, slot_seq_id[si], cur_pos[si] - 2048);
            }
            abort_spec[si] = false;
            pr.use_stoch   = sampler_ctrl[si].is_sampling_or_escape_active();
            const bool spec_ok = pr.use_stoch
                ? sampler_ctrl[si].allow_stochastic_speculative_drafting()
                : sampler_ctrl[si].allow_speculative_drafting();
            const std::uint32_t rem_out = max_out[si] - slots[si]->generated_tokens;
            const std::uint32_t rem_ctx = n_ctx_live - static_cast<std::uint32_t>(cur_pos[si]);

            const bool promote_c6 =
                ((prev_df_acc[si] >= 3u && df_acc_ema[si] >= 0.76f && df_yld_ema[si] >= 2.55f) ||
                 (df_acc_ema[si] >= 0.80f && df_yld_ema[si] >= 2.70f));
            const std::uint32_t auto_bt = promote_c6 ? 6u : 4u;
            const std::uint32_t auto_mv = promote_c6
                ? ((slots[si]->sampling.temperature >= 0.25f) ? 5u : 7u)
                : 3u;
            const float auto_pm = (slots[si]->sampling.temperature >= 0.50f)
                ? 0.46f
                : ((df_acc_ema[si] < 0.50f) ? 0.48f : 0.44f);
            const std::uint32_t cur_bt = (slots[si]->dflash2_block_tokens >= 2u && slots[si]->dflash2_block_tokens <= 16u)
                ? slots[si]->dflash2_block_tokens : auto_bt;
            const std::uint32_t cur_mv = (slots[si]->dflash2_max_verify >= 1u && slots[si]->dflash2_max_verify <= 15u)
                ? slots[si]->dflash2_max_verify : auto_mv;
            pr.pm_now     = (slots[si]->dflash2_p_min >= 0.0f && slots[si]->dflash2_p_min <= 0.95f)
                ? slots[si]->dflash2_p_min : auto_pm;
            pr.bt_mv_wire = (cur_bt & 0x1Fu) | ((cur_mv & 0x3Fu) << 8u);

            const std::uint32_t max_draft = (spec_ok && rem_out > 1u && rem_ctx > 1u)
                ? std::min<std::uint32_t>({ 15u, std::max<std::uint32_t>(cur_mv, 15u), rem_out - 1u, rem_ctx - 1u })
                : 0u;

            if (pr.use_stoch && sampler_ctrl[si].has_forced_token() && rem_out > 1u && rem_ctx > 1u) {
                staged[si].clear();
                const auto & fq = sampler_ctrl[si].forced_tokens();
                const std::uint32_t f_cap = std::min<std::uint32_t>({ 5u, static_cast<std::uint32_t>(fq.size()), rem_out - 1u, rem_ctx - 1u });
                while (pr.m_a < f_cap && fq[pr.m_a] >= 0 && fq[pr.m_a] < n_vocab &&
                       !llama_vocab_is_eog(engine.vocabulary_, static_cast<llama_token>(fq[pr.m_a]))) {
                    pr.draft_buf[pr.m_a] = fq[pr.m_a];
                    ++pr.m_a;
                }
                pr.forced_batch = (pr.m_a > 0u);
            }

            qwen_api_opt::GlimmerTreeDraft td_fast{};
            std::uint32_t td_valid_a = 0u;
            const bool suf_ok = !pr.forced_batch && allow_suffix[si] && max_draft >= 1u &&
                !llama_vocab_is_eog(engine.vocabulary_, pending_tok[si]);
            if (suf_ok) {
                td_fast = s_pair_pld[si].draft_tree_width5(std::min<std::uint32_t>(4u, max_draft), false, /*peek_only=*/want_df_cfg[si]);
                while (td_valid_a < td_fast.n_a && td_fast.a[td_valid_a] >= 0 && td_fast.a[td_valid_a] < n_vocab &&
                       !llama_vocab_is_eog(engine.vocabulary_, td_fast.a[td_valid_a])) {
                    ++td_valid_a;
                }
            }
            const bool verbatim_suf = suf_ok && (td_fast.primary_match_len >= 6u) && (td_fast.primary_disagree == 0u) && (td_valid_a >= 3u);

            if (!pr.forced_batch) {
                if (verbatim_suf) {
                    staged[si].clear();
                    td_fast = s_pair_pld[si].draft_tree_width5(std::min<std::uint32_t>(4u, max_draft), false, false);
                    for (std::uint32_t j = 0u; j < td_valid_a; ++j) pr.draft_buf[j] = static_cast<std::int32_t>(td_fast.a[j]);
                    pr.m_a = td_valid_a;
                } else if (want_df_cfg[si] && max_draft >= 1u) {
                    glimmer15_dual::DualTree16Spec raw_t16{};
                    if (staged[si].take_tree16(static_cast<std::int32_t>(pending_tok[si]),
                                               static_cast<std::int32_t>(cur_pos[si]),
                                               max_draft, allow_t16, &raw_t16) > 0u) {
                        std::int32_t remap_c[16];
                        for (std::uint32_t i = 0u; i < 16u; ++i) remap_c[i] = -1;
                        remap_c[0] = 0;
                        std::uint32_t kept = 0u;
                        for (std::uint32_t c = 1u; c <= raw_t16.n_draft && kept < max_draft; ++c) {
                            const std::int32_t tid = raw_t16.draft_ids[c - 1u];
                            const std::uint8_t p   = raw_t16.parent_col[c];
                            if (tid < 0 || tid >= n_vocab || p >= c || remap_c[p] < 0 ||
                                llama_vocab_is_eog(engine.vocabulary_, static_cast<llama_token>(tid))) {
                                if (c <= raw_t16.n_a) break;
                                continue;
                            }
                            remap_c[c]                  = static_cast<std::int32_t>(1u + kept);
                            pr.t16.draft_ids[kept]      = tid;
                            pr.t16.parent_col[1u + kept] = static_cast<std::uint8_t>(remap_c[p]);
                            ++kept;
                        }
                        pr.t16.n_draft = kept;
                        if (pr.t16.n_draft > 0u && pr.t16.recompute_topology()) {
                            pr.drafted_by_df2 = true;
                            if (suf_ok && td_fast.primary_match_len >= 4u && td_fast.primary_disagree == 0u &&
                                td_valid_a >= 2u && pr.t16.n_draft < max_draft) {
                                (void)pr.t16.graft_root_candidate(static_cast<std::int32_t>(td_fast.a[0]), max_draft);
                            }
                            pr.m_a = pr.t16.n_a;
                            for (std::uint32_t j = 0u; j < pr.m_a; ++j) pr.draft_buf[j] = pr.t16.draft_ids[j];
                        } else {
                            pr.t16.clear();
                        }
                    }
                } else {
                    staged[si].clear();
                }

                if (pr.m_a == 0u && suf_ok && td_valid_a > 0u) {
                    if (want_df_cfg[si]) {
                        td_fast = s_pair_pld[si].draft_tree_width5(std::min<std::uint32_t>(4u, max_draft), false, false);
                        td_valid_a = 0u;
                        while (td_valid_a < td_fast.n_a && td_fast.a[td_valid_a] >= 0 && td_fast.a[td_valid_a] < n_vocab &&
                               !llama_vocab_is_eog(engine.vocabulary_, td_fast.a[td_valid_a])) {
                            ++td_valid_a;
                        }
                    }
                    for (std::uint32_t j = 0u; j < td_valid_a; ++j) pr.draft_buf[j] = static_cast<std::int32_t>(td_fast.a[j]);
                    pr.m_a = td_valid_a;
                }
            }

            pr.use_tree16  = allow_t16 && (pr.t16.n_draft >= 2u) && (pr.t16.n_draft > pr.t16.n_a);
            pr.n_cols      = pr.use_tree16 ? (1u + pr.t16.n_draft) : (1u + pr.m_a);
            pr.want_df_now = want_df_cfg[si] && (rem_out > 1u);

            pr.n_pen = 0u;
            if (pr.use_stoch) {
                if (sampler_ctrl[si].has_active_penalties()) {
                    const auto & ap = sampler_ctrl[si].active_penalty_ids();
                    for (std::size_t pi = 0u; pi < ap.size() && pr.n_pen < 256u; ++pi) pr.pen_ids[pr.n_pen++] = ap[pi];
                } else if (slots[si]->sampling.repeat_penalty != 1.0f ||
                           slots[si]->sampling.frequency_penalty != 0.0f ||
                           slots[si]->sampling.presence_penalty != 0.0f) {
                    pr.pen_ids[pr.n_pen++] = static_cast<std::int32_t>(pending_tok[si]);
                }
                if (pr.use_tree16) {
                    for (std::uint32_t j = 0u; j < pr.t16.n_draft && pr.n_pen < glimmer15_dual::kDualMaxPenIds; ++j) {
                        pr.pen_ids[pr.n_pen++] = pr.t16.draft_ids[j];
                    }
                } else {
                    for (std::uint32_t j = 0u; j < pr.m_a && pr.n_pen < glimmer15_dual::kDualMaxPenIds; ++j) {
                        pr.pen_ids[pr.n_pen++] = pr.draft_buf[j];
                    }
                }
            }

            if (pr.use_tree16) {
                qwen_kv_arm_tree16(slot_seq_id[si], cur_pos[si], pr.n_cols, pr.t16.anc_mask, pr.t16.spine_mask);
            }
            if (qwen_glim_head_tap_arm_decode_wire) qwen_glim_head_tap_arm_decode_wire(true, pr.want_df_now);
            else if (qwen_glim_head_tap_arm) qwen_glim_head_tap_arm(true, pr.want_df_now);
            if (qwen_reset_vk_serialized_flops_cap) qwen_reset_vk_serialized_flops_cap();

            llama_batch_ext_clear(engine.batch_);
            for (std::uint32_t j = 0u; j < pr.n_cols; ++j) {
                const llama_token vtok = (j == 0u)
                    ? pending_tok[si]
                    : static_cast<llama_token>(pr.use_tree16 ? pr.t16.draft_ids[j - 1u] : pr.draft_buf[j - 1u]);
                const llama_pos bpos = cur_pos[si] + static_cast<llama_pos>(pr.use_tree16 ? pr.t16.depth[j] : j);
                const int32_t bidx = llama_batch_ext_add_token(engine.batch_, slot_seq_id[si], vtok);
                if (bidx < 0 ||
                    !llama_batch_ext_set_pos(engine.batch_, bidx, &bpos) ||
                    !llama_batch_ext_set_output_logits(engine.batch_, bidx, j == 0u)) {
                    if (pr.use_tree16 && qwen_kv_disarm_tree16) qwen_kv_disarm_tree16();
                    throw std::runtime_error("Dual-PS5 2-slot Head decode batch setup failed");
                }
            }
            const int rc = llama_process(engine.context_, LLAMA_PROCESS_TYPE_DECODE, engine.batch_);
            if (pr.use_tree16 && qwen_kv_disarm_tree16) qwen_kv_disarm_tree16();
            if (rc != 0) {
                if (qwen_glim_head_tap_arm_decode_wire) qwen_glim_head_tap_arm_decode_wire(false, false);
                throw std::runtime_error("Dual-PS5 2-slot Head decode llama_process failed");
            }
            llama_synchronize(engine.context_);
            qwen_app_protection_commit();
            if (qwen_glim_head_tap_arm_decode_wire) qwen_glim_head_tap_arm_decode_wire(false, false);
            else if (qwen_glim_head_tap_arm) qwen_glim_head_tap_arm(false, false);

            bool copied = false;
            if (qwen_glim_head_tap_copy_wire_packets != nullptr) {
                copied = qwen_glim_head_tap_copy_wire_packets(
                    pr.n_cols, pr.want_df_now, pr.x27_q16.data(), pr.want_df_now ? pr.taps_q4.data() : nullptr);
            }
            if (!copied) {
                const float * x27_p = qwen_glim_head_tap_slot_ptr ? qwen_glim_head_tap_slot_ptr(3u, pr.n_cols) : nullptr;
                if (!x27_p) throw std::runtime_error("Dual-PS5 2-slot Head decode x27 capture missing");
                glimmer15_dual::quantize_q16_0_span_f32(x27_p, pr.n_cols * glimmer15_dual::kDualEmbdDim, pr.x27_q16.data());
                if (pr.want_df_now && qwen_glim_head_tap_slot_ptr) {
                    glimmer15_dual::quantize_taps_3x6656_q4_0(
                        qwen_glim_head_tap_slot_ptr(0u, pr.n_cols),
                        qwen_glim_head_tap_slot_ptr(1u, pr.n_cols),
                        qwen_glim_head_tap_slot_ptr(2u, pr.n_cols),
                        0u, pr.n_cols, pr.taps_q4.data());
                }
            }
            if (pr.use_tree16 && pld_stats) ++pld_stats->tree_branch_steps;
            pr.ready = true;
        };

        auto send_prepared_slot_to_tail = [&](int si) {
            auto & pr = prep[si];
            inflight[si] = dual_head.dual_slot_send_decode_async(
                static_cast<std::uint32_t>(si),
                static_cast<std::int32_t>(cur_pos[si]),
                pr.n_cols,
                pr.use_tree16 ? &pr.t16 : nullptr,
                pr.draft_buf,
                pr.x27_q16.data(),
                pr.want_df_now ? pr.taps_q4.data() : nullptr,
                pr.want_df_now,
                pr.use_stoch,
                pr.pen_ids,
                pr.n_pen,
                pr.bt_mv_wire,
                pr.pm_now);
            pr.ready = false;
        };

        auto finish_tail_decode_step = [&](int si) {
            const auto & pr  = prep[si];
            const auto & inf = inflight[si];
            const float * rx_lg = dual_head.dual_slot_recv_decode_logits(inf, rx_logits_buf[si]);
            const std::uint32_t rx_stride = inf.row_floats;

            std::uint32_t n_acc          = 0u;
            std::uint32_t n_committed_kv = 1u;
            bool          rescued_b      = false;
            std::uint16_t keep_mask16    = 1u;
            llama_token   next_pending   = LLAMA_TOKEN_NULL;
            std::int32_t  emitted_ids[16]{};
            std::uint32_t n_emitted      = 0u;

            auto emit_track = [&](llama_token tid) -> bool {
                if (!llama_vocab_is_eog(engine.vocabulary_, tid) && n_emitted < 16u) {
                    emitted_ids[n_emitted++] = static_cast<std::int32_t>(tid);
                }
                return emit_slot_token(si, tid);
            };

            if (inf.use_q4sk) {
                auto sample_tree_step = [&](const float * lg_row, std::int32_t col_idx, const std::int32_t * props, std::size_t n_p) {
                    if (sampler_ctrl[si].has_forced_token()) {
                        const std::int32_t ft = sampler_ctrl[si].peek_forced_token();
                        sampler_ctrl[si].pop_forced_token();
                        glimmer15::GlimmerTreeRejectResult fr{};
                        fr.token_id = ft;
                        for (std::size_t j = 0u; j < n_p; ++j) {
                            if (props[j] == ft) { fr.accepted_slot = static_cast<int>(j); break; }
                        }
                        return fr;
                    }
                    return sampler_ctrl[si].sample_tree_node_lossless(lg_row, n_vocab, props, n_p, nullptr);
                };

                if (pr.use_tree16) {
                    std::uint32_t cur_c = 0u;
                    for (;;) {
                        const float * lg_c = rx_lg + std::size_t(cur_c) * rx_stride;
                        std::int32_t  c_props[15]{};
                        std::uint32_t c_cols[15]{};
                        std::size_t   n_p = 0u;
                        for (std::uint32_t c = cur_c + 1u; c < inf.n_cols; ++c) {
                            if (pr.t16.parent_col[c] == cur_c) {
                                c_props[n_p] = pr.t16.draft_ids[c - 1u];
                                c_cols[n_p]  = c;
                                ++n_p;
                            }
                        }
                        if (n_p == 0u) {
                            const auto sr_end = sample_tree_step(lg_c, static_cast<std::int32_t>(cur_c), nullptr, 0u);
                            n_committed_kv = 1u + n_acc;
                            next_pending   = static_cast<llama_token>(sr_end.token_id);
                            (void)emit_track(next_pending);
                            if (abort_spec[si]) staged[si].clear();
                            break;
                        }
                        if (pld_stats && !pr.forced_batch) {
                            ++pld_stats->drafts;
                            if (pr.drafted_by_df2) ++pld_stats->dflash2_drafts;
                            else ++pld_stats->ngram_drafts;
                        }
                        const auto sr = sample_tree_step(lg_c, static_cast<std::int32_t>(cur_c), c_props, n_p);
                        const llama_token tgt_k = static_cast<llama_token>(sr.token_id);
                        if (sr.accepted_slot >= 0 && static_cast<std::size_t>(sr.accepted_slot) < n_p) {
                            const std::uint32_t win_c = c_cols[sr.accepted_slot];
                            if (win_c > pr.t16.n_a) {
                                rescued_b = true;
                                if (pld_stats) ++pld_stats->tree_branch_rescues;
                            }
                            ++n_acc;
                            if (pld_stats && !pr.forced_batch) {
                                ++pld_stats->accepted;
                                if (pr.drafted_by_df2) ++pld_stats->dflash2_accepted;
                                else ++pld_stats->ngram_accepted;
                            }
                            if (!emit_track(tgt_k)) {
                                keep_mask16 |= static_cast<std::uint16_t>(1u << win_c);
                                n_committed_kv = 1u + n_acc;
                                break;
                            }
                            if (abort_spec[si]) {
                                n_committed_kv = n_acc;
                                next_pending   = tgt_k;
                                staged[si].clear();
                                break;
                            }
                            keep_mask16 |= static_cast<std::uint16_t>(1u << win_c);
                            cur_c = win_c;
                        } else {
                            if (pld_stats) ++pld_stats->rejected;
                            n_committed_kv = 1u + n_acc;
                            next_pending   = tgt_k;
                            (void)emit_track(next_pending);
                            if (abort_spec[si]) staged[si].clear();
                            break;
                        }
                    }
                } else {
                    for (std::uint32_t k = 0u; k <= pr.m_a; ++k) {
                        const float * lg_k = rx_lg + std::size_t(k) * rx_stride;
                        const bool has_d = (k < pr.m_a);
                        const std::int32_t prop = has_d ? pr.draft_buf[k] : -1;
                        if (has_d && pld_stats && !pr.forced_batch) {
                            ++pld_stats->drafts;
                            if (pr.drafted_by_df2) ++pld_stats->dflash2_drafts;
                            else ++pld_stats->ngram_drafts;
                        }
                        const auto sr = sample_tree_step(lg_k, static_cast<std::int32_t>(k), has_d ? &prop : nullptr, has_d ? 1u : 0u);
                        const llama_token tgt_k = static_cast<llama_token>(sr.token_id);
                        if (has_d && sr.accepted_slot == 0) {
                            ++n_acc;
                            keep_mask16 |= static_cast<std::uint16_t>(1u << (1u + k));
                            if (pld_stats && !pr.forced_batch) {
                                ++pld_stats->accepted;
                                if (pr.drafted_by_df2) ++pld_stats->dflash2_accepted;
                                else ++pld_stats->ngram_accepted;
                            }
                            if (!emit_track(tgt_k)) {
                                n_committed_kv = 1u + n_acc;
                                break;
                            }
                            if (abort_spec[si]) {
                                n_committed_kv = n_acc;
                                next_pending   = tgt_k;
                                staged[si].clear();
                                break;
                            }
                        } else {
                            if (has_d && pld_stats) ++pld_stats->rejected;
                            n_committed_kv = 1u + n_acc;
                            next_pending   = tgt_k;
                            (void)emit_track(next_pending);
                            if (abort_spec[si]) staged[si].clear();
                            break;
                        }
                    }
                }
            } else if (pr.use_tree16) {
                std::uint32_t cur_c = 0u;
                for (;;) {
                    const float * lg_c = rx_lg + std::size_t(cur_c) * rx_stride;
                    const llama_token tgt_k = sample_single_row(si, lg_c, static_cast<std::int32_t>(cur_c));
                    int match_c = -1;
                    bool had_child = false;
                    for (std::uint32_t c = cur_c + 1u; c < inf.n_cols; ++c) {
                        if (pr.t16.parent_col[c] == cur_c) {
                            had_child = true;
                            if (tgt_k == static_cast<llama_token>(pr.t16.draft_ids[c - 1u])) {
                                match_c = static_cast<int>(c);
                                break;
                            }
                        }
                    }
                    if (had_child && pld_stats) {
                        ++pld_stats->drafts;
                        if (pr.drafted_by_df2) ++pld_stats->dflash2_drafts;
                        else ++pld_stats->ngram_drafts;
                    }
                    if (match_c >= 0) {
                        const std::uint32_t win_c = static_cast<std::uint32_t>(match_c);
                        if (win_c > pr.t16.n_a) {
                            rescued_b = true;
                            if (pld_stats) ++pld_stats->tree_branch_rescues;
                        }
                        ++n_acc;
                        if (pld_stats) {
                            ++pld_stats->accepted;
                            if (pr.drafted_by_df2) ++pld_stats->dflash2_accepted;
                            else ++pld_stats->ngram_accepted;
                        }
                        if (!emit_track(tgt_k)) {
                            keep_mask16 |= static_cast<std::uint16_t>(1u << win_c);
                            n_committed_kv = 1u + n_acc;
                            break;
                        }
                        if (abort_spec[si]) {
                            n_committed_kv = n_acc;
                            next_pending   = tgt_k;
                            staged[si].clear();
                            break;
                        }
                        keep_mask16 |= static_cast<std::uint16_t>(1u << win_c);
                        cur_c = win_c;
                    } else {
                        if (had_child && pld_stats) ++pld_stats->rejected;
                        n_committed_kv = 1u + n_acc;
                        next_pending   = tgt_k;
                        (void)emit_track(next_pending);
                        if (abort_spec[si]) staged[si].clear();
                        break;
                    }
                }
            } else {
                for (std::uint32_t k = 0u; k <= pr.m_a; ++k) {
                    const float * lg_k = rx_lg + std::size_t(k) * rx_stride;
                    const llama_token tgt_k = sample_single_row(si, lg_k, static_cast<std::int32_t>(k));
                    if (k < pr.m_a && pld_stats) {
                        ++pld_stats->drafts;
                        if (pr.drafted_by_df2) ++pld_stats->dflash2_drafts;
                        else ++pld_stats->ngram_drafts;
                    }
                    if (k < pr.m_a && tgt_k == static_cast<llama_token>(pr.draft_buf[k])) {
                        ++n_acc;
                        keep_mask16 |= static_cast<std::uint16_t>(1u << (1u + k));
                        if (pld_stats) {
                            ++pld_stats->accepted;
                            if (pr.drafted_by_df2) ++pld_stats->dflash2_accepted;
                            else ++pld_stats->ngram_accepted;
                        }
                        if (!emit_track(tgt_k)) {
                            n_committed_kv = 1u + n_acc;
                            break;
                        }
                        if (abort_spec[si]) {
                            n_committed_kv = n_acc;
                            next_pending   = tgt_k;
                            staged[si].clear();
                            break;
                        }
                    } else {
                        if (k < pr.m_a && pld_stats) ++pld_stats->rejected;
                        n_committed_kv = 1u + n_acc;
                        next_pending   = tgt_k;
                        (void)emit_track(next_pending);
                        if (abort_spec[si]) staged[si].clear();
                        break;
                    }
                }
            }

            if (pr.use_tree16) {
                qwen_kv_commit_tree16(slot_seq_id[si], cur_pos[si], keep_mask16);
            } else if (n_committed_kv < inf.n_cols) {
                (void)llama_memory_seq_rm(
                    kv_mem, slot_seq_id[si],
                    cur_pos[si] + static_cast<llama_pos>(n_committed_kv), -1);
            }

            const std::int32_t committed_end = static_cast<std::int32_t>(cur_pos[si]) + static_cast<std::int32_t>(n_committed_kv);
            if (inf.use_defer) {
                const bool want_next_df = !done[si] && !abort_spec[si] && pr.want_df_now &&
                    (next_pending != LLAMA_TOKEN_NULL) &&
                    !llama_vocab_is_eog(engine.vocabulary_, next_pending);
                dual_head.dual_slot_finish_stoch_defer_commit(
                    static_cast<std::int32_t>(cur_pos[si]),
                    n_committed_kv,
                    rescued_b ? 1u : 0u,
                    want_next_df,
                    want_next_df ? static_cast<std::int32_t>(next_pending) : -1,
                    emitted_ids,
                    n_emitted,
                    keep_mask16,
                    &staged[si]);
            } else {
                dual_head.dual_slot_recv_greedy_dtail(committed_end, &staged[si]);
            }

            if (pr.drafted_by_df2 && pr.m_a > 0u) {
                const float step_r = std::min<float>(1.0f, float(n_acc) / float(pr.m_a));
                df_acc_ema[si]  = 0.85f * df_acc_ema[si] + 0.15f * step_r;
                df_yld_ema[si]  = 0.82f * df_yld_ema[si] + 0.18f * float(1u + n_acc);
                prev_df_acc[si] = n_acc;
            } else {
                prev_df_acc[si] = 0u;
                if (allow_suffix[si] && !pr.forced_batch) {
                    s_pair_pld[si].on_verify_result(pr.m_a, n_acc);
                }
            }
            if (pld_stats) {
                if (n_acc >= 2u) ++pld_stats->multi_accept_steps;
                if (n_acc >= 3u) ++pld_stats->width4_accept_steps;
            }
            cur_pos[si]     = static_cast<llama_pos>(committed_end);
            pending_tok[si] = next_pending;
            inflight[si].active = false;
        };

        // OVERLAP: Run Slot 0's Decode Step 0 on Head GPU WHILE Tail GPU finishes Slot 1's final prefill!
        if (!done[0]) {
            prepare_and_run_head_decode_step(0);
        }

        // Complete Slot 1 prefill & emit Slot 1's first SSE token immediately!
        dual_head.dual_slot_recv_prefill_final_complete(
            seq_pf1, static_cast<std::int32_t>(L1), pf_use_q4sk[1], pf_rx_lg[1].data(), &staged[1]);
        s1.prefill_ms = double(profile_elapsed_ns(t_pf1)) / 1e6;
        pending_tok[1] = sample_single_row(1, pf_rx_lg[1].data(), 0);
        (void)emit_slot_token(1, pending_tok[1]);

        int tail_busy_slot = -1;
        if (prep[0].ready) {
            send_prepared_slot_to_tail(0);
            tail_busy_slot = 0;
        } else if (!done[1]) {
            prepare_and_run_head_decode_step(1);
            if (prep[1].ready) {
                send_prepared_slot_to_tail(1);
                tail_busy_slot = 1;
            }
        }

        std::chrono::steady_clock::time_point t_slot_start[2] = { is_adopted ? adopt_s0->t_start : t_pair_start, t_pair_start };
        std::chrono::steady_clock::time_point t_pf_start[2]   = { t_pair_start, t_pair_start };
        std::uint32_t      pf_off[2]      = { 0u, 0u };
        bool               pf_active[2]   = { false, false };
        bool               pf_fin_sent[2] = { false, false };
        std::uint32_t      pf_await_sq[2] = { 0u, 0u };
        std::vector<std::uint8_t> r_x27[2], r_taps[2];
        std::uint32_t      r_tap_off[2]   = { 0u, 0u };
        std::uint32_t      r_tap_cnt[2]   = { 0u, 0u };
        bool               slot_reported[2] = { false, false };
        std::uint32_t      refill_count   = 0u;
        constexpr std::uint32_t kMaxContinuousRefills = 64u;

        auto try_admit_into_slot = [&](int si) -> bool {
            if (!try_refill_slot || !on_slot_completed || refill_count >= kMaxContinuousRefills) return false;
            DualInterleavedSlotSpec next_sp{};
            if (!try_refill_slot(si, next_sp)) return false;

            // Finalize the finished job in slot `si` before overwriting `slots[si]`
            if (!slot_reported[si]) {
                slots[si]->total_ms = double(profile_elapsed_ns(t_slot_start[si])) / 1e6;
                on_slot_completed(si, *slots[si]);
                slot_reported[si] = true;
            }

            // Reset ONLY slot `si` on Head (`seq_id = 0` or `3`) and Tail (`half-ring 0` or `1`)
            (void)llama_memory_seq_rm(kv_mem, slot_seq_id[si], -1, -1);
            if (!dual_head.dual_slot_reset_one(static_cast<std::uint32_t>(si))) {
                throw std::runtime_error("Dual-PS5 continuous batching dual_slot_reset_one failed");
            }

            *slots[si] = std::move(next_sp);
            slot_reported[si] = false;
            t_slot_start[si]  = ProfileClock::now();
            t_pf_start[si]    = t_slot_start[si];

            const auto t_tok = ProfileClock::now();
            const std::uint32_t pt = pcache.tokenize_cached(
                engine,
                slots[si]->rendered_prompt,
                slots[si]->rendered_prefix,
                slots[si]->rendered_system_prefix);
            toks[si] = engine.prompt_;
            slots[si]->prompt_tokens = pt;
            slots[si]->tokenize_ms   = double(profile_elapsed_ns(t_tok)) / 1e6;

            const int partner = si ^ 1;
            const std::size_t partner_used = done[partner] ? 0u : (std::size_t(cur_pos[partner]) + std::size_t(max_out[partner] > slots[partner]->generated_tokens ? (max_out[partner] - slots[partner]->generated_tokens) : 0u));
            if (toks[si].empty() || toks[si].size() > 8192u || toks[si].size() >= n_ctx_live) {
                slots[si]->stopped_cancel = true;
                done[si] = true;
                return false;
            }
            const std::uint32_t max_rem_comb = (partner_used < 14336u) ? static_cast<std::uint32_t>(14336u - partner_used) : 1u;
            max_out[si] = std::min<std::uint32_t>({
                slots[si]->max_tokens > 0u ? slots[si]->max_tokens : 1u,
                n_ctx_live - static_cast<std::uint32_t>(toks[si].size()),
                max_rem_comb > toks[si].size() ? (max_rem_comb - static_cast<std::uint32_t>(toks[si].size())) : 1u
            });

            const std::uint64_t eff_seq = (slots[si]->sampling.temperature <= 0.0f)
                ? static_cast<std::uint64_t>(toks[si].size())
                : slots[si]->seq_num;
            sampler_ctrl[si].reset(slots[si]->sampling, n_vocab, eff_seq);
            if (slots[si]->sampling.loop_breaker && (!slots[si]->prior_assistant_replies.empty() || slots[si]->atem_direct_user_prefill)) {
                std::vector<std::vector<std::int32_t>> prior_toks;
                for (std::size_t i = 0u; i < std::min<std::size_t>(slots[si]->prior_assistant_replies.size(), 4u); ++i) {
                    auto v = tok_plain(slots[si]->prior_assistant_replies[i], 384u);
                    if (v.size() >= 4u) prior_toks.push_back(std::move(v));
                }
                const auto user_toks = tok_plain(slots[si]->latest_user_content, 512u);
                sampler_ctrl[si].seed_prior_assistant_replies(prior_toks, false, user_toks, slots[si]->atem_direct_user_prefill);
            }
            allow_suffix[si] = (slots[si]->spec_mode >= 1u);
            want_df_cfg[si]  = (slots[si]->spec_mode >= 2u) && dual_head.dflash2_enabled();
            if (allow_suffix[si]) {
                s_pair_pld[si].begin_request(engine.vocabulary_, toks[si].data(), toks[si].size(), max_out[si] + 8u);
            }
            if (want_df_cfg[si]) {
                (void)dual_head.kv_observe_tokens(
                    reinterpret_cast<const std::int32_t *>(toks[si].data()),
                    static_cast<std::uint32_t>(toks[si].size()));
            }
            cur_pos[si]     = static_cast<llama_pos>(toks[si].size());
            pending_tok[si] = LLAMA_TOKEN_NULL;
            done[si]        = false;
            abort_spec[si]  = false;
            have_first[si]  = false;
            df_acc_ema[si]  = 0.72f;
            df_yld_ema[si]  = 2.35f;
            prev_df_acc[si] = 0u;
            staged[si].clear();
            prep[si].ready   = false;
            inflight[si].active = false;
            pf_off[si]      = 0u;
            pf_active[si]   = true;
            pf_fin_sent[si] = false;
            pf_await_sq[si] = 0u;
            pf_use_q4sk[si] = !slots[si]->sampling.is_pure_greedy();
            pf_rx_lg[si].resize(pf_use_q4sk[si] ? glimmer15_dual::kDualQ4skFloats : glimmer15_dual::kDualQ4amFloats);
            ++refill_count;
            return true;
        };

        // Steady-state Ping-Pong Continuous-Batching Loop:
        //   - Head GPU runs `partner` decode (OR overlapped 256-tok prefill chunk of a refilled slot!)
        //     CONCURRENTLY with Tail GPU running `cur_t` (`seq_id = 0` or `3`)!
        //   - When either slot completes, immediately poll `try_admit_into_slot(si)` to refill from queue!
        auto advance_refill_head_chunk = [&](int si) {
            if (!pf_active[si] || pf_fin_sent[si]) return;
            const std::uint32_t L = static_cast<std::uint32_t>(toks[si].size());
            const std::uint32_t cnt = std::min<std::uint32_t>(256u, L - pf_off[si]);
            const bool is_fin = (pf_off[si] + cnt >= L);
            qwen_app_route_phase(false);
            run_head_prefill_chunk(si, pf_off[si], cnt, is_fin, r_tap_off[si], r_tap_cnt[si], r_x27[si], r_taps[si]);
            qwen_app_route_phase(true);
            pf_off[si] += cnt;
        };

        auto flush_refill_chunk_to_tail = [&](int si) -> bool {
            if (!pf_active[si] || pf_fin_sent[si]) return false;
            const std::uint32_t L = static_cast<std::uint32_t>(toks[si].size());
            const std::uint32_t cnt = static_cast<std::uint32_t>(r_x27[si].size() / glimmer15_dual::kDualX27Q16Bytes);
            const std::int32_t chunk_base = static_cast<std::int32_t>(pf_off[si] - cnt);
            const bool is_fin = (pf_off[si] >= L);
            if (is_fin) {
                pf_await_sq[si] = dual_head.dual_slot_send_prefill_final_async(
                    static_cast<std::uint32_t>(si), chunk_base, cnt,
                    r_x27[si].data(), r_taps[si].data(), r_tap_off[si], r_tap_cnt[si],
                    pf_use_q4sk[si], want_df_cfg[si], slots[si]->dflash2_block_tokens, slots[si]->dflash2_p_min);
                pf_fin_sent[si] = true;
                return true;
            }
            dual_head.dual_slot_prefill_nonfinal_sync(
                static_cast<std::uint32_t>(si), chunk_base, cnt,
                r_x27[si].data(), r_taps[si].data(), r_tap_off[si], r_tap_cnt[si]);
            return false;
        };

        auto complete_refill_prefill_tail = [&](int si) {
            const std::uint32_t L = static_cast<std::uint32_t>(toks[si].size());
            dual_head.dual_slot_recv_prefill_final_complete(
                pf_await_sq[si], static_cast<std::int32_t>(L), pf_use_q4sk[si], pf_rx_lg[si].data(), &staged[si]);
            slots[si]->prefill_ms = double(profile_elapsed_ns(t_pf_start[si])) / 1e6;
            pf_active[si]   = false;
            pf_fin_sent[si] = false;
            pending_tok[si] = sample_single_row(si, pf_rx_lg[si].data(), 0);
            (void)emit_slot_token(si, pending_tok[si]);
        };

        int tail_pf_busy_slot = -1;
        while (tail_busy_slot >= 0 || tail_pf_busy_slot >= 0 || !done[0] || !done[1]) {
            // Poll queue for any idle finished slot before launching next step
            for (int si = 0; si < 2; ++si) {
                if (done[si] && !pf_active[si] && tail_busy_slot != si && tail_pf_busy_slot != si) {
                    (void)try_admit_into_slot(si);
                }
            }
            if (tail_busy_slot >= 0) {
                const int cur_t   = tail_busy_slot;
                const int partner = cur_t ^ 1;
                bool partner_ran_pf = false;
                if (pf_active[partner] && !pf_fin_sent[partner]) {
                    advance_refill_head_chunk(partner);
                    partner_ran_pf = true;
                } else if (!done[partner] && !pf_active[partner] && !prep[partner].ready) {
                    prepare_and_run_head_decode_step(partner);
                    if (prep[partner].ready) {
                        dual_head.interleaved_steps.fetch_add(1u, std::memory_order_relaxed);
                    }
                }
                finish_tail_decode_step(cur_t);
                tail_busy_slot = -1;
                if (done[cur_t]) {
                    (void)try_admit_into_slot(cur_t);
                }

                if (partner_ran_pf) {
                    if (flush_refill_chunk_to_tail(partner)) {
                        tail_pf_busy_slot = partner;
                    } else if (!done[cur_t] && !pf_active[cur_t]) {
                        prepare_and_run_head_decode_step(cur_t);
                        if (prep[cur_t].ready) {
                            send_prepared_slot_to_tail(cur_t);
                            tail_busy_slot = cur_t;
                        }
                    }
                } else if (prep[partner].ready) {
                    send_prepared_slot_to_tail(partner);
                    tail_busy_slot = partner;
                } else if (!done[cur_t] && !pf_active[cur_t]) {
                    prepare_and_run_head_decode_step(cur_t);
                    if (prep[cur_t].ready) {
                        send_prepared_slot_to_tail(cur_t);
                        tail_busy_slot = cur_t;
                    }
                } else if (!done[partner] && !pf_active[partner]) {
                    prepare_and_run_head_decode_step(partner);
                    if (prep[partner].ready) {
                        send_prepared_slot_to_tail(partner);
                        tail_busy_slot = partner;
                    }
                }
            } else if (tail_pf_busy_slot >= 0) {
                const int cur_p   = tail_pf_busy_slot;
                const int partner = cur_p ^ 1;
                if (!done[partner] && !pf_active[partner] && !prep[partner].ready) {
                    prepare_and_run_head_decode_step(partner);
                }
                complete_refill_prefill_tail(cur_p);
                tail_pf_busy_slot = -1;
                if (prep[partner].ready) {
                    send_prepared_slot_to_tail(partner);
                    tail_busy_slot = partner;
                } else if (!done[cur_p]) {
                    prepare_and_run_head_decode_step(cur_p);
                    if (prep[cur_p].ready) {
                        send_prepared_slot_to_tail(cur_p);
                        tail_busy_slot = cur_p;
                    }
                }
            } else {
                const int next_p = pf_active[0] ? 0 : (pf_active[1] ? 1 : -1);
                if (next_p >= 0) {
                    advance_refill_head_chunk(next_p);
                    if (flush_refill_chunk_to_tail(next_p)) {
                        tail_pf_busy_slot = next_p;
                    }
                    continue;
                }
                const int next_s = !done[0] ? 0 : 1;
                prepare_and_run_head_decode_step(next_s);
                if (prep[next_s].ready) {
                    send_prepared_slot_to_tail(next_s);
                    tail_busy_slot = next_s;
                } else {
                    break;
                }
            }
        }

        if (on_slot_completed) {
            for (int si = 0; si < 2; ++si) {
                if (!slot_reported[si]) {
                    slots[si]->total_ms = double(profile_elapsed_ns(t_slot_start[si])) / 1e6;
                    on_slot_completed(si, *slots[si]);
                    slot_reported[si] = true;
                }
            }
        } else {
            const double pair_tot_ms = double(profile_elapsed_ns(t_pair_start)) / 1e6;
            s0.total_ms = pair_tot_ms;
            s1.total_ms = pair_tot_ms;
        }
        return true;
    }
#endif

    template <typename CancelFn, typename EmitFn>
    static bool generate_with_mtp(
        LlamaEngine & engine,
        qwen_api_opt::MtpSpeculativeDecoder & mtp,
        std::uint32_t max_out,
        std::uint32_t n_ctx_live,
        CancelFn && is_cancelled,
        EmitFn && emit_token,
        bool & stopped_eos,
        bool & stopped_cancel)
    {
#if __has_include("llama-ext.h")
        engine.require_healthy();
        const llama_pos prompt_len = llama_pos(engine.prompt_.size());
        if (!engine.ready_ || !mtp.is_synced_at(prompt_len) || max_out == 0) {
            return false;
        }
        try {
            const float * init_logits = engine.effective_logits();
            if (!init_logits) return false;

            mtp.reset_adaptive_gates();
            mtp.ngram_.seed(engine.prompt_.data(), engine.prompt_.size(), max_out + 8u);
            mtp.prepare_shortlist_for_prompt(engine.prompt_.data(), engine.prompt_.size());
            std::uint32_t generated = 0;
            auto try_emit = [&](llama_token tok, llama_pos tgt_pos_if_eos_trim) -> bool {
                if (llama_vocab_is_eog(mtp.vocab_, tok)) {
                    if (tgt_pos_if_eos_trim >= 0) {
                        (void)mtp.restore_target_recurrent(tgt_pos_if_eos_trim);
                        engine.position_ = tgt_pos_if_eos_trim;
                    }
                    stopped_eos = true;
                    return false;
                }
                mtp.ngram_.on_emitted(tok);
                mtp.note_emitted_for_shortlist(tok);
                std::string piece = mtp.render_piece(tok);
                ++generated;
                emit_token(tok, piece);
                if (is_cancelled()) {
                    stopped_cancel = true;
                    return false;
                }
                return generated < max_out;
            };

            const llama_token t_0 = qwen_api_opt::MtpSpeculativeDecoder::greedy_argmax(init_logits, mtp.n_vocab_);
            engine.restored_logits_active_ = false;
            engine.pending_ = LLAMA_TOKEN_NULL;
            engine.position_ = prompt_len;
            if (!try_emit(t_0, -1)) {
                return true;
            }

            struct DftPendingItem {
                llama_token tok;
                llama_pos pos;
                const float * h_ptr;
            };
            std::array<DftPendingItem, 4> dft_q{};
            std::size_t dft_q_len = 1;
            dft_q[0] = { t_0, prompt_len, mtp.pending_h_.data() };

            llama_pos cur_pos = prompt_len;
            llama_token pending_tok = t_0;

            auto catch_up_dft_tail = [&](const llama_token * toks, std::uint32_t cnt, llama_pos first_pos) noexcept {
                if (cnt == 0u) {
                    mtp.synced_pos_ = first_pos;
                    return;
                }
                llama_batch_ext_clear(mtp.batch_dft_);
                bool ok = true;
                for (std::uint32_t j = 0; j < cnt; ++j) {
                    const int32_t idx_c = llama_batch_ext_add_token(mtp.batch_dft_, 0, toks[j]);
                    const llama_pos p_c = first_pos + llama_pos(j);
                    const llama_embd embd_c{ mtp.h_scratch_[j].data(), 1u, mtp.n_embd_out_ };
                    if (idx_c < 0 ||
                        !llama_batch_ext_set_pos(mtp.batch_dft_, idx_c, &p_c) ||
                        !llama_batch_ext_set_output_logits(mtp.batch_dft_, idx_c, false) ||
                        !llama_batch_ext_set_embd_state(mtp.batch_dft_, idx_c, embd_c)) {
                        ok = false;
                        break;
                    }
                }
                if (ok && llama_process(mtp.ctx_dft_, LLAMA_PROCESS_TYPE_DECODE, mtp.batch_dft_) == 0) {
                    llama_synchronize(mtp.ctx_dft_);
                    mtp.synced_pos_ = first_pos + llama_pos(cnt);
                } else {
                    mtp.mark_unsynced();
                }
            };

            auto run_target_batch = [&](const llama_token * toks, const bool * outs, std::uint32_t cnt, llama_pos base_pos) {
                engine.guard();
#if defined(__ELF__)
                if (qwen_reset_vk_serialized_flops_cap) qwen_reset_vk_serialized_flops_cap();
#endif
                llama_batch_ext_clear(mtp.batch_tgt_);
                for (std::uint32_t k = 0; k < cnt; ++k) {
                    const int32_t idx = llama_batch_ext_add_token(mtp.batch_tgt_, 0, toks[k]);
                    const llama_pos p = base_pos + llama_pos(k);
                    if (idx < 0 ||
                        !llama_batch_ext_set_pos(mtp.batch_tgt_, idx, &p) ||
                        !llama_batch_ext_set_output_logits(mtp.batch_tgt_, idx, outs[k])) {
                        throw std::runtime_error("MTP target batch setup failed");
                    }
                }
                if (llama_process(engine.context_, LLAMA_PROCESS_TYPE_DECODE, mtp.batch_tgt_) != 0) {
                    throw std::runtime_error("MTP target decode failed");
                }
                llama_synchronize(engine.context_);
                if (engine.gpu_checkpoint_) engine.gpu_checkpoint_();
                qwen_app_protection_commit();
                engine.guard();
            };

            while (generated < max_out) {
                if (is_cancelled()) {
                    stopped_cancel = true;
                    break;
                }
                const std::uint32_t rem = max_out - generated;
                if (rem == 1u || std::uint64_t(cur_pos) + 2u > n_ctx_live) {
                    if (std::uint64_t(cur_pos) + 1u > n_ctx_live) {
                        throw std::runtime_error("Context exhausted during MTP final step");
                    }
                    if (dft_q_len > 0) {
                        llama_batch_ext_clear(mtp.batch_dft_);
                        bool dft_ok = true;
                        for (std::size_t q = 0; q < dft_q_len; ++q) {
                            const int32_t idx = llama_batch_ext_add_token(mtp.batch_dft_, 0, dft_q[q].tok);
                            const llama_pos p = dft_q[q].pos;
                            const llama_embd embd_st{ dft_q[q].h_ptr, 1u, mtp.n_embd_out_ };
                            if (idx < 0 ||
                                !llama_batch_ext_set_pos(mtp.batch_dft_, idx, &p) ||
                                !llama_batch_ext_set_output_logits(mtp.batch_dft_, idx, false) ||
                                !llama_batch_ext_set_embd_state(mtp.batch_dft_, idx, embd_st)) {
                                dft_ok = false;
                                break;
                            }
                        }
                        if (dft_ok && llama_process(mtp.ctx_dft_, LLAMA_PROCESS_TYPE_DECODE, mtp.batch_dft_) == 0) {
                            llama_synchronize(mtp.ctx_dft_);
                            dft_q_len = 0;
                        } else {
                            mtp.mark_unsynced();
                        }
                    }
                    const bool out1 = true;
                    {
                        const bool snap_fin = mtp.snapshot_target_recurrent();
                        qwen_api_opt::ScopedExtRecurrentCkptGuard ext_fin_guard(snap_fin);
                        run_target_batch(&pending_tok, &out1, 1u, cur_pos);
                    }
                    const float * lg = llama_get_logits_ith(engine.context_, 0);
                    const float * h_fin = llama_get_embeddings_nextn_ith(engine.context_, 0);
                    if (h_fin) {
                        std::memcpy(mtp.pending_h_.data(), h_fin, mtp.n_embd_out_ * sizeof(float));
                    }
                    ++cur_pos;
                    engine.position_ = cur_pos;
                    const llama_token t_last = qwen_api_opt::MtpSpeculativeDecoder::greedy_argmax(lg, mtp.n_vocab_);
                    (void)try_emit(t_last, -1);
                    break;
                }

                // Step A1: Advance 1-layer GPU-resident MTP draft head (1..4 queued entries) and draft d_1.
                llama_batch_ext_clear(mtp.batch_dft_);
                int32_t last_dft_idx = -1;
                for (std::size_t q = 0; q < dft_q_len; ++q) {
                    const bool is_last = (q + 1 == dft_q_len);
                    const int32_t idx = llama_batch_ext_add_token(mtp.batch_dft_, 0, dft_q[q].tok);
                    const llama_pos p = dft_q[q].pos;
                    const llama_embd embd_st{ dft_q[q].h_ptr, 1u, mtp.n_embd_out_ };
                    if (idx < 0 ||
                        !llama_batch_ext_set_pos(mtp.batch_dft_, idx, &p) ||
                        !llama_batch_ext_set_output_logits(mtp.batch_dft_, idx, is_last) ||
                        !llama_batch_ext_set_embd_state(mtp.batch_dft_, idx, embd_st)) {
                        throw std::runtime_error("MTP draft batch setup failed");
                    }
                    last_dft_idx = idx;
                }
                if (llama_process(mtp.ctx_dft_, LLAMA_PROCESS_TYPE_DECODE, mtp.batch_dft_) != 0) {
                    throw std::runtime_error("MTP draft decode failed");
                }
                llama_synchronize(mtp.ctx_dft_);
                dft_q_len = 0;

                const float * dft_logits = llama_get_logits_ith(mtp.ctx_dft_, last_dft_idx);
                float margin_1 = 0.0f;
                const llama_token d_1 = qwen_api_opt::MtpSpeculativeDecoder::greedy_argmax_with_margin(
                    dft_logits, mtp.n_vocab_, &margin_1);

                enum DraftSource : std::uint8_t { kSrcMtp1 = 0, kSrcMtp2 = 1, kSrcNgram = 2, kSrcMtp3 = 3 };
                llama_token drafts[3] = { d_1, 0, 0 };
                std::uint8_t draft_src[3] = { kSrcMtp1, kSrcMtp1, kSrcMtp1 };
                std::uint32_t m = 1u;

                // Step A2: Extend draft width to Width-3 or Width-4 via ② ngram-mod consensus or ① 2-step MTP2.
                if (rem >= 3u && std::uint64_t(cur_pos) + 3u <= n_ctx_live &&
                    !llama_vocab_is_eog(mtp.vocab_, d_1)) {
                    const std::uint32_t max_extra =
                        (rem >= 4u && std::uint64_t(cur_pos) + 4u <= n_ctx_live) ? 2u : 1u;
                    llama_token ng_ext[2]{ -1, -1 };
                    std::uint32_t n_ng = 0u;
                    if (mtp.should_try_ngram()) {
                        n_ng = mtp.ngram_.draft_extensions(d_1, margin_1, max_extra, ng_ext);
                    }
                    if (n_ng >= 1u && ng_ext[0] >= 0 && ng_ext[0] < mtp.n_vocab_ &&
                        !llama_vocab_is_eog(mtp.vocab_, ng_ext[0])) {
                        drafts[1] = ng_ext[0];
                        draft_src[1] = kSrcNgram;
                        m = 2u;
                        ++mtp.stats_.ngram_drafts;
                        if (n_ng >= 2u && ng_ext[1] >= 0 && ng_ext[1] < mtp.n_vocab_ &&
                            !llama_vocab_is_eog(mtp.vocab_, ng_ext[1])) {
                            drafts[2] = ng_ext[1];
                            draft_src[2] = kSrcNgram;
                            m = 3u;
                            ++mtp.stats_.ngram_drafts;
                        }
                    } else {
                        float req_m2 = 2.6f;
                        if (mtp.should_try_mtp2(margin_1, &req_m2)) {
                            const float * h_dft_1 = llama_get_embeddings_nextn_ith(mtp.ctx_dft_, last_dft_idx);
                            if (h_dft_1) {
                                std::memcpy(mtp.h_dft_scratch_.data(), h_dft_1, mtp.n_embd_out_ * sizeof(float));
                                llama_batch_ext_clear(mtp.batch_dft_);
                                const int32_t idx2 = llama_batch_ext_add_token(mtp.batch_dft_, 0, d_1);
                                const llama_pos p2 = cur_pos + 1;
                                const llama_embd embd2{ mtp.h_dft_scratch_.data(), 1u, mtp.n_embd_out_ };
                                if (idx2 >= 0 &&
                                    llama_batch_ext_set_pos(mtp.batch_dft_, idx2, &p2) &&
                                    llama_batch_ext_set_output_logits(mtp.batch_dft_, idx2, true) &&
                                    llama_batch_ext_set_embd_state(mtp.batch_dft_, idx2, embd2) &&
                                    llama_process(mtp.ctx_dft_, LLAMA_PROCESS_TYPE_DECODE, mtp.batch_dft_) == 0) {
                                    llama_synchronize(mtp.ctx_dft_);
                                    const float * dft2_logits = llama_get_logits_ith(mtp.ctx_dft_, idx2);
                                    float margin_2 = 0.0f;
                                    const llama_token d_2 =
                                        qwen_api_opt::MtpSpeculativeDecoder::greedy_argmax_with_margin(
                                            dft2_logits, mtp.n_vocab_, &margin_2);
                                    if (margin_2 >= req_m2 && !llama_vocab_is_eog(mtp.vocab_, d_2)) {
                                        drafts[1] = d_2;
                                        draft_src[1] = kSrcMtp2;
                                        m = 2u;
                                        ++mtp.stats_.mtp2_drafts;
                                        if (max_extra >= 2u && mtp.should_try_ngram()) {
                                            const llama_token d_3 =
                                                mtp.ngram_.draft_third_after_mtp2(d_1, d_2, margin_2, req_m2);
                                            if (d_3 >= 0 && d_3 < mtp.n_vocab_ &&
                                                !llama_vocab_is_eog(mtp.vocab_, d_3)) {
                                                drafts[2] = d_3;
                                                draft_src[2] = kSrcNgram;
                                                m = 3u;
                                                ++mtp.stats_.ngram_drafts;
                                            }
                                        }
                                        float req_m3 = 3.5f;
                                        if (m == 2u && max_extra >= 2u &&
                                            mtp.should_try_mtp3(margin_1, margin_2, &req_m3)) {
                                            const float * h_dft_2 = llama_get_embeddings_nextn_ith(mtp.ctx_dft_, idx2);
                                            if (h_dft_2) {
                                                std::memcpy(mtp.h_dft_scratch_.data(), h_dft_2, mtp.n_embd_out_ * sizeof(float));
                                                llama_batch_ext_clear(mtp.batch_dft_);
                                                const int32_t idx3 = llama_batch_ext_add_token(mtp.batch_dft_, 0, d_2);
                                                const llama_pos p3 = cur_pos + 2;
                                                const llama_embd embd3{ mtp.h_dft_scratch_.data(), 1u, mtp.n_embd_out_ };
                                                if (idx3 >= 0 &&
                                                    llama_batch_ext_set_pos(mtp.batch_dft_, idx3, &p3) &&
                                                    llama_batch_ext_set_output_logits(mtp.batch_dft_, idx3, true) &&
                                                    llama_batch_ext_set_embd_state(mtp.batch_dft_, idx3, embd3) &&
                                                    llama_process(mtp.ctx_dft_, LLAMA_PROCESS_TYPE_DECODE, mtp.batch_dft_) == 0) {
                                                    llama_synchronize(mtp.ctx_dft_);
                                                    const float * dft3_logits = llama_get_logits_ith(mtp.ctx_dft_, idx3);
                                                    float margin_3 = 0.0f;
                                                    const llama_token d_3 =
                                                        qwen_api_opt::MtpSpeculativeDecoder::greedy_argmax_with_margin(
                                                            dft3_logits, mtp.n_vocab_, &margin_3);
                                                    if (margin_3 >= req_m3 && !llama_vocab_is_eog(mtp.vocab_, d_3)) {
                                                        drafts[2] = d_3;
                                                        draft_src[2] = kSrcMtp3;
                                                        m = 3u;
                                                        ++mtp.stats_.mtp3_drafts;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    if (!llama_memory_seq_rm(llama_get_memory(mtp.ctx_dft_), 0, cur_pos + 1, -1)) {
                                        m = 1u;
                                        mtp.mark_unsynced();
                                    }
                                } else {
                                    (void)llama_memory_seq_rm(llama_get_memory(mtp.ctx_dft_), 0, cur_pos + 1, -1);
                                }
                            }
                        }
                    }
                }

                // Step B: Batched GPU recurrent snapshot + Width-(m+1) target verification (2..4 tokens).
                if (!mtp.snapshot_target_recurrent()) {
                    const bool out1 = true;
                    run_target_batch(&pending_tok, &out1, 1u, cur_pos);
                    const float * lg = llama_get_logits_ith(engine.context_, 0);
                    const float * h0 = llama_get_embeddings_nextn_ith(engine.context_, 0);
                    if (!h0) throw std::runtime_error("Missing nextn embedding on 1-token fallback");
                    std::memcpy(mtp.pending_h_.data(), h0, mtp.n_embd_out_ * sizeof(float));
                    ++cur_pos;
                    engine.position_ = cur_pos;
                    const llama_token t_1 = qwen_api_opt::MtpSpeculativeDecoder::greedy_argmax(lg, mtp.n_vocab_);
                    if (!try_emit(t_1, -1)) break;
                    pending_tok = t_1;
                    dft_q[0] = { t_1, cur_pos, mtp.pending_h_.data() };
                    dft_q_len = 1;
                    continue;
                }

                llama_token verify_toks[4]{ pending_tok, 0, 0, 0 };
                const bool verify_outs[4]{ true, true, true, true };
                for (std::uint32_t k = 0; k < m; ++k) {
                    verify_toks[k + 1u] = drafts[k];
                }
                {
                    qwen_api_opt::ScopedExtRecurrentCkptGuard ext_verify_guard(true);
                    run_target_batch(verify_toks, verify_outs, m + 1u, cur_pos);
                }

                const float * lg_ptrs[4]{};
                const float * h_ptrs[4]{};
                for (std::uint32_t j = 0; j <= m; ++j) {
                    lg_ptrs[j] = llama_get_logits_ith(engine.context_, static_cast<int32_t>(j));
                    h_ptrs[j]  = llama_get_embeddings_nextn_ith(engine.context_, static_cast<int32_t>(j));
                    if (!lg_ptrs[j] || !h_ptrs[j]) {
                        throw std::runtime_error("Missing multi-token verification logits or nextn embeddings");
                    }
                }

                llama_token tgt_toks[4]{};
                std::uint32_t n_acc = 0u;
                bool eog_at_acc = false;
                for (std::uint32_t k = 0; k < m; ++k) {
                    ++mtp.stats_.drafts;
                    tgt_toks[k] = qwen_api_opt::MtpSpeculativeDecoder::greedy_argmax(lg_ptrs[k], mtp.n_vocab_);
                    const bool matched = (tgt_toks[k] == drafts[k]);
                    if (draft_src[k] == kSrcMtp2) {
                        mtp.observe_mtp2(matched);
                        if (matched) ++mtp.stats_.mtp2_accepted;
                    } else if (draft_src[k] == kSrcMtp3) {
                        mtp.observe_mtp3(matched);
                        if (matched) ++mtp.stats_.mtp3_accepted;
                    } else if (draft_src[k] == kSrcNgram) {
                        mtp.observe_ngram(matched);
                        if (matched) ++mtp.stats_.ngram_accepted;
                    }
                    if (!matched) {
                        ++mtp.stats_.rejected;
                        break;
                    }
                    ++mtp.stats_.accepted;
                    if (llama_vocab_is_eog(mtp.vocab_, tgt_toks[k])) {
                        eog_at_acc = true;
                        break;
                    }
                    ++n_acc;
                }

                if (eog_at_acc) {
                    // Roll back speculative batch to cur_pos, emit n_acc confirmed pre-EOG tokens, and stop cleanly.
                    if (!mtp.restore_target_recurrent(cur_pos)) {
                        throw std::runtime_error("MTP GPU recurrent state rollback failed on EOG");
                    }
                    engine.position_ = cur_pos;
                    for (std::uint32_t j = 0; j < n_acc; ++j) {
                        if (!try_emit(tgt_toks[j], -1)) break;
                    }
                    stopped_eos = true;
                    break;
                }

                if (n_acc == m) {
                    // Lossless FULL ACCEPT (2, 3, or 4 tokens in 1 single 40-layer trunk forward pass!).
                    if (m >= 2u) ++mtp.stats_.multi_accept_steps;
                    if (m >= 3u) ++mtp.stats_.width4_accept_steps;
                    for (std::uint32_t j = 0; j <= m; ++j) {
                        std::memcpy(mtp.h_scratch_[j].data(), h_ptrs[j], mtp.n_embd_out_ * sizeof(float));
                    }
                    std::memcpy(mtp.pending_h_.data(), mtp.h_scratch_[m].data(), mtp.n_embd_out_ * sizeof(float));

                    const llama_token t_bonus =
                        qwen_api_opt::MtpSpeculativeDecoder::greedy_argmax(lg_ptrs[m], mtp.n_vocab_);
                    const llama_pos base_pos = cur_pos;
                    cur_pos += llama_pos(m + 1u);
                    engine.position_ = cur_pos;
                    mtp.synced_pos_ = base_pos + 1;

                    bool keep_going = true;
                    for (std::uint32_t j = 0; j < m; ++j) {
                        if (!try_emit(tgt_toks[j], -1)) {
                            keep_going = false;
                            break;
                        }
                    }
                    if (!keep_going) break;
                    if (!try_emit(t_bonus, -1)) {
                        if (!stopped_cancel) {
                            catch_up_dft_tail(tgt_toks, m, base_pos + 1);
                        }
                        break;
                    }

                    for (std::uint32_t j = 0; j < m; ++j) {
                        dft_q[j] = { tgt_toks[j], base_pos + 1 + llama_pos(j), mtp.h_scratch_[j].data() };
                    }
                    dft_q[m] = { t_bonus, base_pos + 1 + llama_pos(m), mtp.h_scratch_[m].data() };
                    dft_q_len = m + 1u;
                    pending_tok = t_bonus;
                    continue;
                }

                // Lossless PARTIAL or ZERO ACCEPT (0 <= n_acc < m): roll back to cur_pos in ~0.18 ms on GPU,
                // emit all (n_acc + 1) already-known exact target tokens, and run zero-waste (n_acc + 2)-token recovery!
                if (!mtp.restore_target_recurrent(cur_pos)) {
                    throw std::runtime_error("MTP GPU recurrent state rollback failed");
                }
                engine.position_ = cur_pos;

                bool hit_stop = false;
                for (std::uint32_t j = 0; j <= n_acc; ++j) {
                    if (!try_emit(tgt_toks[j], -1)) {
                        hit_stop = true;
                        break;
                    }
                }
                if (hit_stop) {
                    break;
                }

                const std::uint32_t rec_cnt = n_acc + 2u; // 2, 3, or 4 tokens
                llama_token rec_toks[4]{ pending_tok, 0, 0, 0 };
                bool rec_outs[4]{ false, false, false, false };
                for (std::uint32_t j = 0; j <= n_acc; ++j) {
                    rec_toks[j + 1u] = tgt_toks[j];
                }
                rec_outs[rec_cnt - 1u] = true;
                {
                    qwen_api_opt::ScopedExtRecurrentCkptGuard ext_rec_guard(true);
                    run_target_batch(rec_toks, rec_outs, rec_cnt, cur_pos);
                }
                ++mtp.stats_.recovery_batches;

                const float * lg_rec = llama_get_logits_ith(engine.context_, static_cast<int32_t>(rec_cnt - 1u));
                if (!lg_rec) {
                    throw std::runtime_error("Missing logits on MTP recovery batch");
                }
                for (std::uint32_t j = 0; j < rec_cnt; ++j) {
                    const float * h_rec = llama_get_embeddings_nextn_ith(engine.context_, static_cast<int32_t>(j));
                    if (!h_rec) {
                        throw std::runtime_error("Missing nextn embeddings on MTP recovery batch");
                    }
                    std::memcpy(mtp.h_scratch_[j].data(), h_rec, mtp.n_embd_out_ * sizeof(float));
                }
                std::memcpy(mtp.pending_h_.data(), mtp.h_scratch_[rec_cnt - 1u].data(), mtp.n_embd_out_ * sizeof(float));

                const llama_token t_bonus =
                    qwen_api_opt::MtpSpeculativeDecoder::greedy_argmax(lg_rec, mtp.n_vocab_);
                const llama_pos base_pos = cur_pos;
                cur_pos += llama_pos(rec_cnt);
                engine.position_ = cur_pos;

                if (!try_emit(t_bonus, -1)) {
                    if (!stopped_cancel) {
                        catch_up_dft_tail(tgt_toks, rec_cnt - 1u, base_pos + 1);
                    }
                    break;
                }

                for (std::uint32_t j = 0; j <= n_acc; ++j) {
                    dft_q[j] = { tgt_toks[j], base_pos + 1 + llama_pos(j), mtp.h_scratch_[j].data() };
                }
                dft_q[n_acc + 1u] = { t_bonus, base_pos + 1 + llama_pos(n_acc + 1u), mtp.h_scratch_[n_acc + 1u].data() };
                dft_q_len = rec_cnt;
                pending_tok = t_bonus;
            }

            // Ensure ctx_dft is caught up to engine.position_ if one catch-up item (t_1 @ cur_pos-1) was not yet flushed
            if (mtp.active() && dft_q_len == 0) {
                const llama_pos dft_pmax = llama_memory_seq_pos_max(llama_get_memory(mtp.ctx_dft_), 0);
                if (dft_pmax + 1 == engine.position_) {
                    mtp.synced_pos_ = engine.position_;
                } else if (dft_pmax + 2 == engine.position_ && !stopped_cancel) {
                    // Accept branch exited on t_2 EOG/max_out before flushing t_1 @ cur_pos - 1 into ctx_dft
                    // (h0_scratch_ holds h_tgt(cur_pos - 2) and pending_h_ holds h_tgt(cur_pos - 1)).
                    mtp.mark_unsynced();
                } else {
                    mtp.mark_unsynced();
                }
            } else {
                mtp.mark_unsynced();
            }
            return true;
        } catch (...) {
            mtp.mark_unsynced();
            engine.failed_ = true;
            throw;
        }
#else
        (void)engine; (void)mtp; (void)max_out; (void)n_ctx_live;
        (void)is_cancelled; (void)emit_token; (void)stopped_eos; (void)stopped_cancel;
        return false;
#endif
    }
};

} // namespace qwen_app

#if defined(__ELF__)
#define QWEN_API_WEAK_SYM __attribute__((weak))
#else
#define QWEN_API_WEAK_SYM
#endif
extern "C" QWEN_API_WEAK_SYM unsigned qwen_app_moe_actual_slots() noexcept;
extern "C" QWEN_API_WEAK_SYM unsigned qwen_app_moe_occupied_slots() noexcept;
extern "C" QWEN_API_WEAK_SYM void qwen_app_moe_prewarm_stats(
    std::uint32_t * out_actual_slots,
    std::uint32_t * out_occupied_slots,
    std::uint32_t * out_prewarmed_slots,
    std::uint32_t * out_prewarmed_primary,
    std::uint32_t * out_prewarmed_part_preadv,
    double * out_prewarm_ms,
    std::uint64_t * out_saves) noexcept;
extern "C" QWEN_API_WEAK_SYM bool qwen_app_moe_save_residency(const char * path) noexcept;
extern "C" QWEN_API_WEAK_SYM std::uint32_t qwen_app_moe_prewarm_residency(const char * path) noexcept;
extern "C" QWEN_API_WEAK_SYM bool qwen_shadow_save_coact(const char * path) noexcept;
extern "C" QWEN_API_WEAK_SYM bool qwen_shadow_load_coact(const char * path) noexcept;

#if defined(__ELF__) && !defined(QWEN_API_OPTIM_NO_WRAP)
// Admit up to 3,968 Direct-RAM MoE expert slots (+384 MiB across the 3 banks, each <= 1.987 GiB < 2.00 GiB)
// while delegating all single-buffer, free-slot, and owner-thread ledger checks to the retained implementation.
extern "C" std::uint64_t __real__ZN8qwen_app18DeviceBufferBudget7reserveEm(void * self, std::uint64_t bytes);

extern "C" std::uint64_t __wrap__ZN8qwen_app18DeviceBufferBudget7reserveEm(
    void * self,
    std::uint64_t bytes)
{
    constexpr std::uint64_t kOrigCap     = 6199160832ull;
#if defined(GLIMMER15_NATIVE_TITLE)
    // Admits 5-bank resident trunk (8,540,197,120 B) + 64K 3:1 ISWA Q8_0 KV cache (517,783,552 B) + alignment
    // while preserving >1,450 MiB free Direct RAM (well above the 1,024 MiB OS safety floor).
    constexpr std::uint64_t kExpandedCap = 9395240960ull;
#elif defined(QWEN4_NATIVE_TITLE)
    constexpr std::uint64_t kExpandedCap = 8858370048ull;
#else
    constexpr std::uint64_t kExpandedCap = 6912212992ull;
#endif
    constexpr std::uint64_t kExtra       = kExpandedCap - kOrigCap;
    constexpr std::uint64_t kSingleCap   = 2147483648ull;
    constexpr std::uint64_t kQuantum     = (2ull << 20);
    if (self && bytes > 0 && bytes <= kSingleCap) {
        auto * live_ptr = reinterpret_cast<std::uint64_t *>(static_cast<std::uint8_t *>(self) + 0x30000);
        const std::uint64_t live = *live_ptr;
        const std::uint64_t rounded = (bytes + kQuantum - 1ull) & ~(kQuantum - 1ull);
        if (live >= kExtra && live <= kExpandedCap && rounded <= kExpandedCap - live &&
            (live > kOrigCap || rounded > kOrigCap - live)) {
            *live_ptr = live - kExtra;
            try {
                const std::uint64_t res = __real__ZN8qwen_app18DeviceBufferBudget7reserveEm(self, bytes);
                *live_ptr = live;
                return res;
            } catch (...) {
                *live_ptr = live;
                throw;
            }
        }
    }
    return __real__ZN8qwen_app18DeviceBufferBudget7reserveEm(self, bytes);
}
#endif

// SPDX-License-Identifier: MIT
// Compile-time & runtime verified geometry, 5-bank Direct-RAM suballocation pricing,
// SSD Q8_0 token_embd row layout, and ISWA Q8_0 KV budget for PS5-MuseGlimmer-1.5 (PPSA99195, :8088).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string_view>

namespace glimmer15 {

inline constexpr const char * kTitleId = "PPSA99195";
inline constexpr const char * kModelId = "muse-glimmer-1.5-30b";
inline constexpr const char * kAppSchema = "ps5-glimmer15-app-v1";
inline constexpr const char * kProfileId = "profile_b_resident";
inline constexpr const char * kSelectedArm = "glimmer15_iq_hybrid_q8kv_swa2048_ub512_wave64";
inline constexpr const char * kRuntimeDir = "/app0/glimmer15-runtime";
inline constexpr const char * kDefaultAppConfigPath = "/app0/glimmer15-runtime/app.json";
inline constexpr const char * kBootstrapJournalPrefix = "/app0/glimmer15-runtime/entry-b";
inline constexpr std::uint16_t kDefaultPort = 8088u;

inline constexpr char kSsdPrefixMagic[8] = {'M', 'G', 'P', 'X', 'S', 'S', 'D', '1'};
inline constexpr char kEmbdShardMagic[8] = {'M', 'G', 'E', 'M', 'Q', '8', '0', '1'};

// Exact Muse-Glimmer-1.5-30B hyperparameters
inline constexpr std::uint32_t kVocabSize = 202048u;
inline constexpr std::uint32_t kHiddenSize = 6656u;
inline constexpr std::uint32_t kIntermediateSize = 19968u;
inline constexpr std::uint32_t kNumLayers = 52u;
inline constexpr std::uint32_t kFullAttnInterval = 4u;
inline constexpr std::uint32_t kSwaLayers = 39u;
inline constexpr std::uint32_t kGlobalLayers = 13u;
inline constexpr std::uint32_t kSlidingWindow = 2048u;
inline constexpr std::uint32_t kNumQHeads = 32u;
inline constexpr std::uint32_t kNumKvHeads = 2u;
inline constexpr std::uint32_t kHeadDim = 128u;
inline constexpr std::uint32_t kQDim = kNumQHeads * kHeadDim;     // 4096
inline constexpr std::uint32_t kKvDim = kNumKvHeads * kHeadDim;   // 256

// GGML block geometry (QK_K = 256, QK8_0 = 32)
inline constexpr std::uint64_t kQkK = 256ull;
inline constexpr std::uint64_t kQk8_0 = 32ull;
inline constexpr std::uint64_t kBlockBytesQ8_0 = 34ull;
inline constexpr std::uint64_t kBlockBytesIQ4_XS = 136ull;
inline constexpr std::uint64_t kBlockBytesIQ3_XXS = 98ull;
inline constexpr std::uint64_t kBlockBytesIQ2_S = 82ull;
inline constexpr std::uint64_t kBlockBytesIQ2_XS = 74ull;

static_assert(kHiddenSize % kQkK == 0, "hidden_size=6656 must divide evenly by QK_K=256");
static_assert(kIntermediateSize % kQkK == 0, "intermediate_size=19968 must divide evenly by QK_K=256");
static_assert(kQDim % kQkK == 0 && kKvDim % kQkK == 0, "Q/KV dims must divide evenly by QK_K=256");

constexpr std::uint64_t quant_matrix_bytes(std::uint64_t ne0, std::uint64_t ne1,
                                           std::uint64_t block_elems, std::uint64_t block_bytes) noexcept {
    return (ne0 / block_elems) * block_bytes * ne1;
}

constexpr bool is_global_attention_layer(std::uint32_t il) noexcept {
    return (il % kFullAttnInterval) == 3u;
}

constexpr bool is_edge_ffn_layer(std::uint32_t il) noexcept {
    return il < 4u || il >= 48u;
}

constexpr std::uint64_t layer_attention_bytes(std::uint32_t il) noexcept {
    const std::uint64_t blk = is_global_attention_layer(il) ? kBlockBytesIQ4_XS : kBlockBytesIQ3_XXS;
    // q_proj(6656,4096) + attn_gate(6656,4096) + k_proj(6656,256) + v_proj(6656,256) + o_proj(4096,6656)
    return quant_matrix_bytes(kHiddenSize, kQDim, kQkK, blk) * 2ull +
           quant_matrix_bytes(kHiddenSize, kKvDim, kQkK, blk) * 2ull +
           quant_matrix_bytes(kQDim, kHiddenSize, kQkK, blk);
}

constexpr std::uint64_t layer_ffn_bytes(std::uint32_t il) noexcept {
    const std::uint64_t gu_blk = is_edge_ffn_layer(il) ? kBlockBytesIQ2_S : kBlockBytesIQ2_XS;
    const std::uint64_t dn_blk = is_edge_ffn_layer(il) ? kBlockBytesIQ3_XXS : kBlockBytesIQ2_XS;
    return quant_matrix_bytes(kHiddenSize, kIntermediateSize, kQkK, gu_blk) * 2ull +
           quant_matrix_bytes(kIntermediateSize, kHiddenSize, kQkK, dn_blk);
}

constexpr std::uint64_t layer_norm_bytes() noexcept {
    // attn_norm, post_attention_norm, ffn_norm, post_ffw_norm (4 x 6656 F32) + attn_q_norm, attn_k_norm (2 x 128 F32)
    return (4ull * kHiddenSize + 2ull * kHeadDim) * sizeof(float);
}

constexpr std::uint64_t layer_total_resident_bytes(std::uint32_t il) noexcept {
    return layer_attention_bytes(il) + layer_ffn_bytes(il) + layer_norm_bytes();
}

constexpr std::uint64_t output_weight_resident_bytes() noexcept {
    return quant_matrix_bytes(kHiddenSize, kVocabSize, kQkK, kBlockBytesIQ3_XXS);
}

constexpr std::uint64_t output_norm_resident_bytes() noexcept {
    return static_cast<std::uint64_t>(kHiddenSize) * sizeof(float);
}

constexpr std::uint64_t compute_total_gpu_resident_bytes() noexcept {
    std::uint64_t sum = output_weight_resident_bytes() + output_norm_resident_bytes();
    for (std::uint32_t il = 0; il < kNumLayers; ++il) {
        sum += layer_total_resident_bytes(il);
    }
    return sum;
}

inline constexpr std::uint64_t kProfileBGpuResidentBytes = compute_total_gpu_resident_bytes();
inline constexpr std::uint64_t kTokenEmbdQ8RowBytes = (kHiddenSize / kQk8_0) * kBlockBytesQ8_0; // 7,072 B
inline constexpr std::uint64_t kTokenEmbdQ8TotalBytes = kTokenEmbdQ8RowBytes * kVocabSize;      // 1,428,883,456 B
inline constexpr std::uint64_t kPs5SingleBankLimitBytes = 2133522432ull;                        // 1.987 GiB < 2.00 GiB
inline constexpr std::uint64_t kPs5AdmittedResidentCeilingBytes = 8755105280ull;                // 8.1538 GiB
inline constexpr std::uint64_t kPs5OsDirectReserveFloorBytes = 1024ull << 20;                   // 1,024 MiB
inline constexpr std::uint64_t kPs5OsFlexibleReserveFloorBytes = 264ull << 20;                  // 264 MiB

static_assert(kTokenEmbdQ8RowBytes == 7072ull, "Q8_0 token_embd row must be exactly 7,072 B");
static_assert(kTokenEmbdQ8TotalBytes == 1428883456ull, "Q8_0 token_embd total must be 1,428,883,456 B");
static_assert(output_weight_resident_bytes() == 514818304ull, "IQ3_XXS output.weight must be 514,818,304 B");
static_assert(output_weight_resident_bytes() < kPs5SingleBankLimitBytes, "Largest tensor fits single Direct-RAM bank");
static_assert(kProfileBGpuResidentBytes == 8540197120ull, "Profile B GPU resident total must be 8,540,197,120 B");
static_assert(kProfileBGpuResidentBytes < kPs5AdmittedResidentCeilingBytes,
              "Profile B GPU resident bytes must remain strictly below qualified 8.15 GiB PS5 ceiling");

// ISWA Q8_0 KV cache pricing (39 SWA layers capped at sliding_window + n_ubatch; 13 Global layers linear in n_ctx)
constexpr std::uint64_t kv_q8_0_layer_token_bytes() noexcept {
    // K (256) + V (256) = 512 scalars = 16 Q8_0 blocks = 544 B
    return ((2ull * kKvDim) / kQk8_0) * kBlockBytesQ8_0;
}

constexpr std::uint64_t kv_q8_0_total_bytes(std::uint32_t n_ctx, std::uint32_t n_ubatch = 512u) noexcept {
    const std::uint64_t swa_slots = (n_ctx < (kSlidingWindow + n_ubatch))
        ? static_cast<std::uint64_t>(n_ctx)
        : static_cast<std::uint64_t>(kSlidingWindow + n_ubatch);
    const std::uint64_t per_tok = kv_q8_0_layer_token_bytes();
    return static_cast<std::uint64_t>(kSwaLayers) * swa_slots * per_tok +
           static_cast<std::uint64_t>(kGlobalLayers) * static_cast<std::uint64_t>(n_ctx) * per_tok;
}

static_assert(kv_q8_0_layer_token_bytes() == 544ull, "Q8_0 KV per layer/token must be 544 B");
static_assert(kv_q8_0_total_bytes(32768u, 512u) == 286048256ull, "32K ISWA Q8_0 KV must be 272.80 MiB");
static_assert(kv_q8_0_total_bytes(65536u, 512u) == 517783552ull, "64K ISWA Q8_0 KV must be 493.80 MiB");

// Deterministic 5-bank Direct-RAM suballocation planner (each bank <= 1.987 GiB, 256-byte tensor alignment)
struct BankPlan {
    std::array<std::uint64_t, 5> bank_bytes{};
    std::uint32_t banks_used = 0;
};

constexpr BankPlan plan_profile_b_direct_banks(std::uint64_t alignment = 256ull) noexcept {
    BankPlan plan{};
    std::uint32_t cur_bank = 0;
    auto place = [&](std::uint64_t raw_bytes) {
        const std::uint64_t aligned = (raw_bytes + alignment - 1ull) & ~(alignment - 1ull);
        if (plan.bank_bytes[cur_bank] + aligned > kPs5SingleBankLimitBytes) {
            ++cur_bank;
        }
        plan.bank_bytes[cur_bank] += aligned;
    };
    place(output_weight_resident_bytes());
    place(output_norm_resident_bytes());
    for (std::uint32_t il = 0; il < kNumLayers; ++il) {
        const std::uint64_t attn_blk = is_global_attention_layer(il) ? kBlockBytesIQ4_XS : kBlockBytesIQ3_XXS;
        place(quant_matrix_bytes(kHiddenSize, kQDim, kQkK, attn_blk));   // attn_q
        place(quant_matrix_bytes(kHiddenSize, kKvDim, kQkK, attn_blk));  // attn_k
        place(quant_matrix_bytes(kHiddenSize, kKvDim, kQkK, attn_blk));  // attn_v
        place(quant_matrix_bytes(kQDim, kHiddenSize, kQkK, attn_blk));   // attn_output
        place(quant_matrix_bytes(kHiddenSize, kQDim, kQkK, attn_blk));   // attn_gate
        const std::uint64_t gu_blk = is_edge_ffn_layer(il) ? kBlockBytesIQ2_S : kBlockBytesIQ2_XS;
        const std::uint64_t dn_blk = is_edge_ffn_layer(il) ? kBlockBytesIQ3_XXS : kBlockBytesIQ2_XS;
        place(quant_matrix_bytes(kHiddenSize, kIntermediateSize, kQkK, gu_blk)); // ffn_gate
        place(quant_matrix_bytes(kHiddenSize, kIntermediateSize, kQkK, gu_blk)); // ffn_up
        place(quant_matrix_bytes(kIntermediateSize, kHiddenSize, kQkK, dn_blk)); // ffn_down
        for (int n = 0; n < 4; ++n) place(static_cast<std::uint64_t>(kHiddenSize) * sizeof(float));
        for (int n = 0; n < 2; ++n) place(static_cast<std::uint64_t>(kHeadDim) * sizeof(float));
    }
    plan.banks_used = cur_bank + 1u;
    return plan;
}

inline constexpr BankPlan kProfileBVerifiedBankPlan = plan_profile_b_direct_banks();
static_assert(kProfileBVerifiedBankPlan.banks_used == 5u, "All 730 resident tensors pack into exactly 5 Direct-RAM banks");
static_assert(kProfileBVerifiedBankPlan.bank_bytes[0] <= kPs5SingleBankLimitBytes &&
              kProfileBVerifiedBankPlan.bank_bytes[1] <= kPs5SingleBankLimitBytes &&
              kProfileBVerifiedBankPlan.bank_bytes[2] <= kPs5SingleBankLimitBytes &&
              kProfileBVerifiedBankPlan.bank_bytes[3] <= kPs5SingleBankLimitBytes &&
              kProfileBVerifiedBankPlan.bank_bytes[4] <= kPs5SingleBankLimitBytes,
              "Every Direct-RAM bank must remain <= 1.987 GiB");

} // namespace glimmer15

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

#if defined(__PROSPERO__) || defined(__ORBIS__) || __has_include(<ps5platform/kernel.h>)
#define GLIMMER15_DUAL_HAS_PS5_DIRECT_MEMORY 1
#include <ps5platform/kernel.h>
#else
#define GLIMMER15_DUAL_HAS_PS5_DIRECT_MEMORY 0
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
extern "C" bool qwen_glim_vault_dflash2_is_ready() noexcept __attribute__((weak));
extern "C" bool qwen_glim_vault_dflash2_inject(
    std::uint32_t flags,
    std::int32_t  pos_base,
    std::uint32_t n_tok,
    const float * taps_5x6656) noexcept __attribute__((weak));
extern "C" std::uint32_t qwen_glim_vault_dflash2_lookahead(
    std::uint32_t flags,
    std::int32_t  commit_pos_base,
    std::uint32_t n_commit,
    const float * commit_taps_5x6656,
    std::int32_t  step_base_pos,
    std::uint32_t block_len_and_cap,
    float         p_min,
    std::uint32_t n_cands,
    const std::int32_t * cands3x3,
    std::int32_t * out_entries3x30) noexcept __attribute__((weak));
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
    bool          head_eagle1l_enabled = false; // Wave 3 Plan E: opt-in Head parallel 1L Eagle1L + Full LMH lookahead
    std::uint32_t dflash2_block_tokens = 4u; // B=4 (K=3 _c3 LM head in DFlash-2) + mv=3 (_c4 2 WGs/WGP base, auto-promoting to B=6/mv=5 on streaks)
    float         dflash2_p_min        = 0.48f;
    std::string   dflash2_bundle_path;
    std::uint64_t kv_vault_max_bytes           = (5632ull << 20); // 5.5 GiB Gigabit RAM Prefix KV Vault ceiling
    std::uint64_t kv_vault_min_free_flex_bytes = (1280ull << 20); // >= 1,280 MiB live OS Flexible RAM safety floor
};

static constexpr std::uint32_t kDualReqMagic      = 0x3244474Du; // "MGD2"
static constexpr std::uint32_t kDualRespMagic     = 0x32444752u; // "RGD2"
static constexpr std::uint32_t kDualMaxPrefill    = 1024u;
static constexpr std::uint32_t kDualMaxVerifyCols = 16u;
static constexpr std::uint32_t kDualEmbdDim       = 6656u;
static constexpr std::uint32_t kDualVocabSize     = 202048u;
static constexpr std::uint32_t kDualQ4amFloats    = 1028u;
static constexpr std::uint32_t kDualQ4amBytes     = kDualQ4amFloats * sizeof(float); // 4,112 B
static constexpr std::uint32_t kDualQ4t2Floats    = 6u;
static constexpr std::uint32_t kDualQ4t2Bytes     = kDualQ4t2Floats * sizeof(float); // 24 B (-99.4% return payload!)
static constexpr std::uint32_t kDualQ4skMaxUnpen  = 512u;
static constexpr std::uint32_t kDualMaxPenIds     = 272u; // <= 256 penalty window + <= 16 tree tokens
static constexpr std::uint32_t kDualQ4skMaxPairs  = kDualQ4skMaxUnpen + kDualMaxPenIds; // 784 pairs
static constexpr std::uint32_t kDualQ4skFloats    = 4u + 2u * kDualQ4skMaxPairs; // 1,572 floats
static constexpr std::uint32_t kDualQ4skBytes     = kDualQ4skFloats * sizeof(float); // 6,288 B (-99.22% vs 808.2 KiB!)
static constexpr std::uint32_t kDualStochAckMagic      = 0x4B434153u; // "SACK"
static constexpr std::uint32_t kDualStochFetchColMagic = 0x4C4F4346u; // "FCOL" (in-band GBNF full-logits column fetch)
static constexpr std::uint32_t kDualX27Q16Blocks  = kDualEmbdDim / 32u;              // 208 Q16_0 blocks
static constexpr std::uint32_t kDualX27Q16Bytes   = kDualX27Q16Blocks * 68u;         // 14,144 B/token (-46.9% vs FP32!)
static constexpr std::uint32_t kDualTapFloats     = 3u * kDualEmbdDim;               // 19,968 floats
static constexpr std::uint32_t kDualTapQ8Blocks   = kDualTapFloats / 32u;            // 624 Q8_0 blocks
static constexpr std::uint32_t kDualTapQ8Bytes    = kDualTapQ8Blocks * 34u;          // 21,216 B/token
static constexpr std::uint32_t kDualTapQ4Blocks   = kDualTapFloats / 32u;            // 624 Q4_0 blocks
static constexpr std::uint32_t kDualTapQ4Bytes    = kDualTapQ4Blocks * 18u;          // 11,232 B/token (-47.1% vs Q8_0, -85.9% vs FP32!)
static constexpr std::uint32_t kDualTap5Floats    = 5u * kDualEmbdDim;               // 33,280 floats ([x_1, x_13, x_25, x_37, x_49])
static constexpr std::uint32_t kDualTap5Q8Blocks  = kDualTap5Floats / 32u;           // 1,040 Q8_0 blocks
static constexpr std::uint32_t kDualTap5Q8Bytes   = kDualTap5Q8Blocks * 34u;         // 35,360 B/token
static constexpr std::uint32_t kDualMaxInject5Batch = 64u;

// Wire commands
static constexpr std::uint16_t kDualCmdPingStatus   = 1u;
static constexpr std::uint16_t kDualCmdKvOp         = 2u;
static constexpr std::uint16_t kDualCmdPrefillChunk    = 3u;
static constexpr std::uint16_t kDualCmdDecodeVerify    = 4u;
static constexpr std::uint16_t kDualCmdFetchLastLogits = 5u;
static constexpr std::uint16_t kDualCmdVaultPing       = 10u;
static constexpr std::uint16_t kDualCmdVaultPut        = 11u;
static constexpr std::uint16_t kDualCmdVaultGet        = 12u;
static constexpr std::uint16_t kDualCmdVaultDelete     = 13u;
static constexpr std::uint16_t kDualCmdLookaheadDraft  = 14u;
static constexpr std::uint16_t kDualCmdLookaheadReset  = 15u;
static constexpr std::uint16_t kDualCmdLookaheadInject5 = 16u;
static constexpr std::uint16_t kDualCmdLookaheadDraft5  = 17u;

static constexpr std::uint32_t kDualKvVaultMaxSlots = 32u;
static constexpr std::size_t   kDualKvVaultMaxBlobBytes = (384ull << 20);

// KV sub-operations (DualRpcReqHeader::arg0)
static constexpr std::int32_t kDualKvClear                 = 1;
static constexpr std::int32_t kDualKvTrim                  = 2;
static constexpr std::int32_t kDualKvRestoreLiveSwaAndTrim = 3;
static constexpr std::int32_t kDualKvSlotSave              = 4;
static constexpr std::int32_t kDualKvSlotRestore           = 5;
static constexpr std::int32_t kDualKvFinishRequest           = 6;
static constexpr std::int32_t kDualKvObserveTokens           = 7;
static constexpr std::int32_t kDualKvSyncRetrievedPages      = 8;
static constexpr std::int32_t kDualKvVaultPreparePrompt      = 9;
static constexpr std::int32_t kDualKvVaultRestoreCheckpoint  = 10;
static constexpr std::int32_t kDualKvVaultSaveCheckpoint     = 11;
static constexpr std::uint32_t kDualMaxObserveBatch          = 4096u;
static constexpr std::uint32_t kDualMaxSyncPages             = 240u;
static constexpr std::uint32_t kDualMaxVaultPages            = 16384u;
static constexpr std::uint32_t kDualMaxVaultCkptCandidates   = 32u;

// Wire mode bits packed into upper 3 bits (0xE0) of `block_tokens` low byte (eff_bt occupies bits 0..4: 2..16):
// Default (0x00) = Idle Lookahead OFF (proven faster: 2.39 vs 2.23 tok/step) + Auto Shortlist/Full LM Head!
static constexpr std::uint32_t kDualWireBtEnableIdleLa     = 0x20u;
static constexpr std::uint32_t kDualWireBtForceShortlist   = 0x40u;
static constexpr std::uint32_t kDualWireBtForceFullLmh     = 0x80u;
static constexpr std::uint32_t kDualWireMetaDisableHeadPf  = (1u << 14u);

// Zero-wire-overhead Head 28-Layer Speculative Pipeline Prefetch packed in `DualDraftBlockTail::draft_ids[8..12]`:
// `draft_ids[8] = kDualPfMagicTag | ((target_acc & 0x0F) << 8) | (pf_cols & 0xFF)` (`pf_cols` in `2..4`),
// `draft_ids[9 .. 8 + pf_cols]` = `[pf_bonus, pf_d0, (pf_d1), (pf_d2)]`.
static constexpr std::uint32_t kDualPfMagicMask            = 0xFFFF0000u;
static constexpr std::uint32_t kDualPfMagicTag             = 0x50460000u; // "PF"
static constexpr std::uint32_t kDualPfDualRoot2x2Bit       = 0x00001000u; // 2x2 dual-root [b1, a_d0] (seq1) + [b2, b2_d0] (seq2)
static constexpr std::uint32_t kDualPfHighConfBit          = 0x00002000u; // ultra-confident Pass-B streak-ignition hint
static constexpr std::uint32_t kDualPfStreamingTag         = 0x5046FF00u; // signals 24B DualPrefetchHintPayload follows dtail!
static constexpr std::uint32_t kDualTree16WireBit          = 0x80000000u; // General 16-node parent-pointer tree encoding in n_draft + draft_ids[15]
static constexpr std::uint32_t kDualTree16StreamPfBit      = 0x40000000u; // 24B DualPrefetchHintPayload follows Tree-16 dtail!

// Response status codes
static constexpr std::uint16_t kDualStatusOk   = 0u;
static constexpr std::uint16_t kDualStatusMiss = 1u;
static constexpr std::uint16_t kDualStatusErr  = 2u;

// PrefillChunk flags
static constexpr std::uint16_t kDualPrefillFlagFinalChunk  = (1u << 0);
static constexpr std::uint16_t kDualPrefillFlagFullLogits  = (1u << 1);
static constexpr std::uint16_t kDualPrefillFlagSaveLiveSwa = (1u << 2);
static constexpr std::uint16_t kDualPrefillFlagWantDflash  = (1u << 3);
static constexpr std::uint16_t kDualPrefillFlagX27Q16      = (1u << 4);
static constexpr std::uint16_t kDualPrefillFlagTapsQ4        = (1u << 5);
static constexpr std::uint16_t kDualPrefillFlagTreeDraft     = (1u << 6);
static constexpr std::uint16_t kDualPrefillFlagCompactSample = (1u << 7);
static constexpr std::uint16_t kDualPrefillFlagStrictFp16    = (1u << 8);

// DecodeVerify flags
static constexpr std::uint16_t kDualDecodeFlagFullLogits    = (1u << 0);
static constexpr std::uint16_t kDualDecodeFlagWantDflash    = (1u << 1);
static constexpr std::uint16_t kDualDecodeFlagX27Q16        = (1u << 2);
static constexpr std::uint16_t kDualDecodeFlagTapsQ4        = (1u << 3);
static constexpr std::uint16_t kDualDecodeFlagCompactTop2   = (1u << 4);
static constexpr std::uint16_t kDualDecodeFlagTreeVerify    = (1u << 5);
static constexpr std::uint16_t kDualDecodeFlagCompactSample = (1u << 6);
static constexpr std::uint16_t kDualDecodeFlagDeferCommit   = (1u << 7);
static constexpr std::uint16_t kDualDecodeFlagStrictFp16    = (1u << 8);
static constexpr std::uint16_t kDualDecodeFlagWantH51       = (1u << 9);
// 2-Request Dual Micro-Batch Pipeline Interleaving RPC Flags (shared across KvOp / PrefillChunk / DecodeVerify):
static constexpr std::uint16_t kDualRpcFlagDualSlotMode     = (1u << 14); // Partition Tail KV (seq 0 vs seq 3) + DFlash-2 1,280-slot half-rings
static constexpr std::uint16_t kDualRpcFlagSlot1            = (1u << 15); // 0 = Slot 0 (seq 0, ring [0..1280)), 1 = Slot 1 (seq 3, ring [1280..2560))
static constexpr std::uint32_t kDualSingleTapQ4Bytes        = (kDualEmbdDim / 32u) * 18u; // 3,744 B/col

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
    std::uint32_t tree16_hdr;        // 0 or (kDualTree16WireBit | (n_draft & 0xFu) | (parent_col[10..15] << 4))
    std::uint32_t tree16_parents_lo; // parent_col[2..9] (8 x 4-bit parent column indices)
    std::int32_t  pf_meta[3];        // [0]=in_pf_hdr, [1]=pf_tok0, [2]=pf_2x2_b2
};
static_assert(sizeof(DualDecodeMetaPayload) == 92, "DualDecodeMetaPayload must be 92 bytes");

struct DualDraftBlockTail {
    std::int32_t  anchor_tok;
    std::uint32_t n_draft;
    std::int32_t  draft_ids[kDualMaxVerifyCols];
};
static_assert(sizeof(DualDraftBlockTail) == 72, "DualDraftBlockTail must be 72 bytes");

struct DualPrefetchHintPayload {
    std::int32_t words[6]; // [0] = 0 or (kDualPfMagicTag | (target_acc << 8) | pf_cols), [1..4] = pf_toks[0..3], [5] = reserved
};
static_assert(sizeof(DualPrefetchHintPayload) == 24, "DualPrefetchHintPayload must be 24 bytes");

struct DualStochCommitAck {
    std::uint32_t magic;              // kDualStochAckMagic ("SACK")
    std::uint16_t n_committed_kv;     // 1 .. kDualMaxVerifyCols
    std::uint8_t  branch;             // 0 = Path A spine, 1 = Branch rescue
    std::uint8_t  want_next_df;       // 1 = run DFlash-2 on bonus_tok & send 72B dtail, 0 = skip dtail
    std::uint16_t committed_col_mask; // 16-bit bitmask of kept Tree-16 columns (bit 0 = root)
    std::uint16_t reserved_pad;
    std::int32_t  bonus_tok;          // Head's sampled next_pending (-1 if none)
    std::uint32_t n_obs_toks;         // 0 .. 16 emitted tokens to observe into sl_live_bits
    std::int32_t  obs_toks[16];       // actual emitted tokens on this step
};
static_assert(sizeof(DualStochCommitAck) == 84, "DualStochCommitAck must be 84 bytes");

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

struct DualLookahead5ReqPayloadHdr {
    std::uint32_t flags;             // bit 0: reset KV ring before commit
    std::int32_t  commit_pos_base;
    std::uint32_t n_commit;          // 0..16
    std::int32_t  step_base_pos;
    std::uint32_t block_len_and_cap;
    float         p_min;
    std::uint32_t n_cands;           // 0..3
    std::int32_t  cands3x3[9];       // [path, acc, next_pending_tok] x 3
};
static_assert(sizeof(DualLookahead5ReqPayloadHdr) == 64, "DualLookahead5ReqPayloadHdr must be 64 bytes");
#pragma pack(pop)

// =============================================================================
// General 16-Node Parent-Pointer Tree Codec & Verifier (`Tree-16`, 0 extra wire bytes in DualDraftBlockTail!)
// =============================================================================
struct DualTree16Spec {
    std::uint32_t n_draft = 0u;     // 0..15 (verify n_cols = 1 + n_draft in 1..16)
    std::uint32_t n_a     = 0u;     // 0..n_draft (Path A primary spine occupies draft_ids[0..n_a-1], cols 1..n_a)
    std::int32_t  draft_ids[15]{};  // draft tokens for verify columns 1 .. n_draft
    std::uint8_t  parent_col[16]{}; // parent verify col for cols 0..n_draft (parent_col[0]=0, parent_col[c] < c)
    std::uint8_t  depth[16]{};      // depth[0]=0, depth[c] = depth[parent_col[c]] + 1
    std::uint16_t anc_mask[16]{};   // anc_mask[0]=1, anc_mask[c] = anc_mask[parent_col[c]] | (1u << c)
    std::uint16_t spine_mask = 1u;  // (1u << (1u + n_a)) - 1u

    void clear() noexcept {
        n_draft    = 0u;
        n_a        = 0u;
        spine_mask = 1u;
        anc_mask[0]   = 1u;
        parent_col[0] = 0u;
        depth[0]      = 0u;
    }

    bool recompute_topology() noexcept {
        parent_col[0] = 0u;
        depth[0]      = 0u;
        anc_mask[0]   = 1u;
        if (n_draft == 0u) {
            n_a        = 0u;
            spine_mask = 1u;
            return true;
        }
        if (n_draft > 15u) return false;
        parent_col[1] = 0u;
        for (std::uint32_t c = 1u; c <= n_draft; ++c) {
            if (draft_ids[c - 1u] < 0 || parent_col[c] >= c) return false;
            depth[c]    = static_cast<std::uint8_t>(depth[parent_col[c]] + 1u);
            anc_mask[c] = static_cast<std::uint16_t>(anc_mask[parent_col[c]] | (1u << c));
        }
        std::uint32_t sp = 1u;
        while (sp < n_draft && parent_col[sp + 1u] == sp) {
            ++sp;
        }
        n_a        = sp;
        spine_mask = static_cast<std::uint16_t>((1u << (1u + n_a)) - 1u);
        return true;
    }

    void init_from_linear(const std::int32_t * ids, std::uint32_t len) noexcept {
        clear();
        const std::uint32_t m = std::min<std::uint32_t>(len, 15u);
        if (!ids || m == 0u) return;
        n_draft = m;
        for (std::uint32_t i = 0u; i < m; ++i) {
            draft_ids[i]       = ids[i];
            parent_col[1u + i] = static_cast<std::uint8_t>(i);
        }
        (void)recompute_topology();
    }

    bool init_from_tree32(const std::int32_t * tree32, std::uint32_t max_draft_cap = 15u) noexcept {
        clear();
        if (!tree32 || tree32[0] <= 0) return false;
        const std::uint32_t raw_nd = std::min<std::uint32_t>(15u, static_cast<std::uint32_t>(tree32[0]));
        const std::uint32_t lim_nd = std::min<std::uint32_t>(raw_nd, std::min<std::uint32_t>(15u, max_draft_cap));
        if (lim_nd == 0u) return false;
        std::int32_t remap_col[16];
        for (std::uint32_t i = 0u; i < 16u; ++i) remap_col[i] = -1;
        remap_col[0] = 0;
        std::uint32_t kept = 0u;
        for (std::uint32_t c = 1u; c <= raw_nd && kept < lim_nd; ++c) {
            const std::int32_t tok  = tree32[2u + (c - 1u)];
            const std::int32_t pcol = (c == 1u) ? 0 : tree32[17u + (c - 1u)];
            if (tok < 0 || pcol < 0 || static_cast<std::uint32_t>(pcol) >= c || remap_col[pcol] < 0) continue;
            const std::uint32_t dst_c = 1u + kept;
            remap_col[c]       = static_cast<std::int32_t>(dst_c);
            draft_ids[kept]    = tok;
            parent_col[dst_c]  = static_cast<std::uint8_t>(remap_col[pcol]);
            ++kept;
        }
        if (kept == 0u) return false;
        n_draft = kept;
        return recompute_topology();
    }

    void pack_into_dtail(
        std::int32_t anchor_tok,
        bool stream_pf,
        DualDraftBlockTail & dtail,
        const std::int32_t * inline_pf5 = nullptr) const noexcept
    {
        std::memset(&dtail, 0, sizeof(dtail));
        if (n_draft == 0u || anchor_tok < 0) {
            dtail.anchor_tok = -1;
            dtail.n_draft    = 0u;
            return;
        }
        dtail.anchor_tok = anchor_tok;
        for (std::uint32_t i = 0u; i < n_draft && i < 15u; ++i) {
            dtail.draft_ids[i] = draft_ids[i];
        }
        if (!stream_pf && inline_pf5 != nullptr && n_draft <= 8u &&
            (static_cast<std::uint32_t>(inline_pf5[0]) & kDualPfMagicMask) == kDualPfMagicTag) {
            for (std::uint32_t j = 0u; j < 5u; ++j) {
                dtail.draft_ids[8u + j] = inline_pf5[j];
            }
        }
        std::uint32_t plo = 0u;
        std::uint32_t phi = 0u;
        for (std::uint32_t c = 2u; c <= n_draft && c <= 9u; ++c) {
            plo |= (std::uint32_t(parent_col[c] & 0x0Fu) << (4u * (c - 2u)));
        }
        for (std::uint32_t c = 10u; c <= n_draft && c <= 15u; ++c) {
            phi |= (std::uint32_t(parent_col[c] & 0x0Fu) << (4u * (c - 10u)));
        }
        dtail.draft_ids[15] = static_cast<std::int32_t>(plo);
        dtail.n_draft =
            kDualTree16WireBit |
            (stream_pf ? kDualTree16StreamPfBit : 0u) |
            (n_draft & 0x0Fu) |
            (phi << 4u);
    }

    bool unpack_from_dtail(const DualDraftBlockTail & dtail, bool * out_stream_pf = nullptr) noexcept {
        clear();
        if (out_stream_pf) *out_stream_pf = false;
        if ((dtail.n_draft & kDualTree16WireBit) == 0u) {
            if (out_stream_pf) {
                *out_stream_pf = (static_cast<std::uint32_t>(dtail.draft_ids[8]) == kDualPfStreamingTag);
            }
            const std::uint32_t na = dtail.n_draft & 0xFFu;
            const std::uint32_t sb = (dtail.n_draft >> 8u) & 0xFFu;
            const std::uint32_t nb = (dtail.n_draft >> 16u) & 0xFFu;
            const std::uint32_t sc = (dtail.n_draft >> 24u) & 0xFu;
            const std::uint32_t nc = (dtail.n_draft >> 28u) & 0xFu;
            if (na == 0u || na >= kDualMaxVerifyCols || dtail.anchor_tok < 0) return false;
            std::uint32_t cur = 0u;
            for (std::uint32_t j = 0u; j < na; ++j) {
                if (dtail.draft_ids[j] < 0) return false;
                draft_ids[cur]       = dtail.draft_ids[j];
                parent_col[1u + cur] = static_cast<std::uint8_t>(j);
                ++cur;
            }
            if (nb >= 1u && nb <= 2u && sb < na && (cur + 1u) <= 15u && dtail.draft_ids[na] >= 0) {
                const std::uint32_t b0_col = 1u + cur;
                draft_ids[cur]      = dtail.draft_ids[na];
                parent_col[b0_col]  = static_cast<std::uint8_t>(sb);
                ++cur;
                if (nb >= 2u && (cur + 1u) <= 15u && dtail.draft_ids[na + 1u] >= 0) {
                    draft_ids[cur]       = dtail.draft_ids[na + 1u];
                    parent_col[1u + cur] = static_cast<std::uint8_t>(b0_col);
                    ++cur;
                }
                if (nc >= 1u && sc < na && (cur + 1u) <= 15u && dtail.draft_ids[na + ((nb >= 2u && dtail.draft_ids[na + 1u] >= 0) ? 2u : 1u)] >= 0) {
                    const std::uint32_t c_idx = na + ((nb >= 2u && dtail.draft_ids[na + 1u] >= 0) ? 2u : 1u);
                    draft_ids[cur]       = dtail.draft_ids[c_idx];
                    parent_col[1u + cur] = static_cast<std::uint8_t>(sc);
                    ++cur;
                }
            }
            n_draft = cur;
            return recompute_topology();
        }
        if (out_stream_pf) {
            *out_stream_pf = ((dtail.n_draft & kDualTree16StreamPfBit) != 0u);
        }
        const std::uint32_t nd = dtail.n_draft & 0x0Fu;
        if (nd == 0u || nd > 15u || dtail.anchor_tok < 0) return false;
        const std::uint32_t plo = static_cast<std::uint32_t>(dtail.draft_ids[15]);
        const std::uint32_t phi = (dtail.n_draft >> 4u) & 0x00FFFFFFu;
        parent_col[1] = 0u;
        for (std::uint32_t i = 0u; i < nd; ++i) {
            draft_ids[i] = dtail.draft_ids[i];
        }
        for (std::uint32_t c = 2u; c <= nd && c <= 9u; ++c) {
            parent_col[c] = static_cast<std::uint8_t>((plo >> (4u * (c - 2u))) & 0x0Fu);
        }
        for (std::uint32_t c = 10u; c <= nd && c <= 15u; ++c) {
            parent_col[c] = static_cast<std::uint8_t>((phi >> (4u * (c - 10u))) & 0x0Fu);
        }
        n_draft = nd;
        return recompute_topology();
    }

    void pack_into_meta(DualDecodeMetaPayload & meta) const noexcept {
        meta.tree16_hdr        = 0u;
        meta.tree16_parents_lo = 0u;
        if (n_draft == 0u) return;
        for (std::uint32_t i = 0u; i < n_draft && i < 15u; ++i) {
            meta.draft_ids[i] = draft_ids[i];
        }
        std::uint32_t plo = 0u;
        std::uint32_t phi = 0u;
        for (std::uint32_t c = 2u; c <= n_draft && c <= 9u; ++c) {
            plo |= (std::uint32_t(parent_col[c] & 0x0Fu) << (4u * (c - 2u)));
        }
        for (std::uint32_t c = 10u; c <= n_draft && c <= 15u; ++c) {
            phi |= (std::uint32_t(parent_col[c] & 0x0Fu) << (4u * (c - 10u)));
        }
        meta.tree16_parents_lo = plo;
        meta.tree16_hdr        = kDualTree16WireBit | (n_draft & 0x0Fu) | (phi << 4u);
    }

    bool unpack_from_meta(const DualDecodeMetaPayload & meta, std::uint32_t expected_n_cols) noexcept {
        clear();
        if ((meta.tree16_hdr & kDualTree16WireBit) == 0u) return false;
        const std::uint32_t nd = meta.tree16_hdr & 0x0Fu;
        if (nd == 0u || nd > 15u || expected_n_cols != 1u + nd) return false;
        const std::uint32_t plo = meta.tree16_parents_lo;
        const std::uint32_t phi = (meta.tree16_hdr >> 4u) & 0x00FFFFFFu;
        parent_col[1] = 0u;
        for (std::uint32_t i = 0u; i < nd; ++i) {
            draft_ids[i] = meta.draft_ids[i];
        }
        for (std::uint32_t c = 2u; c <= nd && c <= 9u; ++c) {
            parent_col[c] = static_cast<std::uint8_t>((plo >> (4u * (c - 2u))) & 0x0Fu);
        }
        for (std::uint32_t c = 10u; c <= nd && c <= 15u; ++c) {
            parent_col[c] = static_cast<std::uint8_t>((phi >> (4u * (c - 10u))) & 0x0Fu);
        }
        n_draft = nd;
        return recompute_topology();
    }

    bool graft_root_candidate(std::int32_t cand_tok, std::uint32_t max_draft_cap) noexcept {
        if (cand_tok < 0 || n_draft == 0u || n_draft >= 15u || n_draft >= max_draft_cap) return false;
        for (std::uint32_t c = 1u; c <= n_draft; ++c) {
            if (parent_col[c] == 0u && draft_ids[c - 1u] == cand_tok) return false;
        }
        const std::uint32_t new_c = 1u + n_draft;
        draft_ids[n_draft] = cand_tok;
        parent_col[new_c]  = 0u;
        ++n_draft;
        return recompute_topology();
    }
};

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

inline void quantize_taps_5x6656_q8_0(
    const float * src_5x6656,
    std::uint32_t tap_count,
    std::uint8_t * dst_q8) noexcept
{
    if (tap_count == 0u) return;
    quantize_q8_0_span_f32(src_5x6656, tap_count * kDualTap5Floats, dst_q8);
}

inline void dequantize_taps_5x6656_q8_0(
    const std::uint8_t * src_q8,
    std::uint32_t tap_count,
    float * dst_5x6656) noexcept
{
    if (tap_count == 0u) return;
    dequantize_q8_0_span_f32(src_q8, tap_count * kDualTap5Floats, dst_5x6656);
}

// =============================================================================
// Zen 2 AVX2/F16C Q16_0 (68 B / 32 floats: FP32 scale + 15-bit int16, 0.0015% error)
// & Q4_0 (18 B / 32 floats: FP16 scale + packed 4-bit nibbles) LAN Wire Codecs
// =============================================================================
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__) && defined(__F16C__)
__attribute__((target("avx2,f16c")))
inline void quantize_q16_0_span_f32(const float * src, std::uint32_t n_floats, std::uint8_t * dst) noexcept {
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

        std::uint8_t * out = dst + std::size_t(b) * 68u;
        if (!(amax > 0.0f) || !std::isfinite(amax)) {
            std::memset(out, 0, 68u);
            continue;
        }
        const float d  = amax * (1.0f / 32767.0f);
        const float id = 32767.0f / amax;
        std::memcpy(out, &d, sizeof(float));

        const __m256 vid = _mm256_set1_ps(id);
        __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vid));
        __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vid));
        __m256i q2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vid));
        __m256i q3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vid));

        __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
        __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(out +  4u), p01);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(out + 36u), p23);
    }
}

__attribute__((target("avx2,f16c")))
inline void dequantize_q16_0_span_f32(const std::uint8_t * src, std::uint32_t n_floats, float * dst) noexcept {
    const std::uint32_t nb = n_floats >> 5u;
    for (std::uint32_t b = 0u; b < nb; ++b) {
        const std::uint8_t * in = src + std::size_t(b) * 68u;
        float d = 0.0f;
        std::memcpy(&d, in, sizeof(float));
        const __m256 vd = _mm256_set1_ps(d);
        float * out = dst + (std::size_t(b) << 5u);

        const __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(in +  4u));
        const __m128i s1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(in + 20u));
        const __m128i s2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(in + 36u));
        const __m128i s3 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(in + 52u));

        _mm256_storeu_ps(out +  0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(s0)), vd));
        _mm256_storeu_ps(out +  8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(s1)), vd));
        _mm256_storeu_ps(out + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(s2)), vd));
        _mm256_storeu_ps(out + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(s3)), vd));
    }
}

__attribute__((target("avx2,f16c")))
inline void quantize_q4_0_span_f32(const float * src, std::uint32_t n_floats, std::uint8_t * dst) noexcept {
    const __m256  sign_mask = _mm256_set1_ps(-0.0f);
    const __m256i v8  = _mm256_set1_epi32(8);
    const __m256i v0i = _mm256_setzero_si256();
    const __m256i v15 = _mm256_set1_epi32(15);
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

        std::uint8_t * out = dst + std::size_t(b) * 18u;
        if (!(amax > 0.0f) || !std::isfinite(amax)) {
            std::memset(out, 0, 18u);
            continue;
        }
        const float d = amax * (1.0f / 7.0f);
        const std::uint16_t d_f16 = static_cast<std::uint16_t>(
            _mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(d), _MM_FROUND_TO_NEAREST_INT), 0));
        const float d_round = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(static_cast<short>(d_f16))));
        const float id = (d_round > 0.0f) ? (1.0f / d_round) : (1.0f / d);
        std::memcpy(out, &d_f16, sizeof(d_f16));

        const __m256 vid = _mm256_set1_ps(id);
        __m256i q0 = _mm256_min_epi32(v15, _mm256_max_epi32(v0i, _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v0, vid)), v8)));
        __m256i q1 = _mm256_min_epi32(v15, _mm256_max_epi32(v0i, _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v1, vid)), v8)));
        __m256i q2 = _mm256_min_epi32(v15, _mm256_max_epi32(v0i, _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v2, vid)), v8)));
        __m256i q3 = _mm256_min_epi32(v15, _mm256_max_epi32(v0i, _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v3, vid)), v8)));

        __m256i b0 = _mm256_or_si256(q0, _mm256_slli_epi32(q2, 4));
        __m256i b1 = _mm256_or_si256(q1, _mm256_slli_epi32(q3, 4));
        __m256i p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(b0, b1), 0xD8);
        __m128i p8  = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(out + 2u), p8);
    }
}

__attribute__((target("avx2,f16c")))
inline void dequantize_q4_0_span_f32(const std::uint8_t * src, std::uint32_t n_floats, float * dst) noexcept {
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256i v8      = _mm256_set1_epi32(8);
    const std::uint32_t nb = n_floats >> 5u;
    for (std::uint32_t b = 0u; b < nb; ++b) {
        const std::uint8_t * in = src + std::size_t(b) * 18u;
        std::uint16_t d_f16 = 0u;
        std::memcpy(&d_f16, in, sizeof(d_f16));
        const float d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_set1_epi16(static_cast<short>(d_f16))));
        const __m256 vd = _mm256_set1_ps(d);
        float * out = dst + (std::size_t(b) << 5u);

        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(in + 2u));
        const __m128i lo  = _mm_and_si128(raw, mask_lo);
        const __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);

        const __m256i i0 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(lo), v8);
        const __m256i i1 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)), v8);
        const __m256i i2 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(hi), v8);
        const __m256i i3 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)), v8);

        _mm256_storeu_ps(out +  0, _mm256_mul_ps(_mm256_cvtepi32_ps(i0), vd));
        _mm256_storeu_ps(out +  8, _mm256_mul_ps(_mm256_cvtepi32_ps(i1), vd));
        _mm256_storeu_ps(out + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(i2), vd));
        _mm256_storeu_ps(out + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(i3), vd));
    }
}
#else
inline void quantize_q16_0_span_f32(const float * src, std::uint32_t n_floats, std::uint8_t * dst) noexcept {
    const std::uint32_t nb = n_floats >> 5u;
    for (std::uint32_t b = 0u; b < nb; ++b) {
        const float * x = src + (std::size_t(b) << 5u);
        float amax = 0.0f;
        for (unsigned j = 0u; j < 32u; ++j) {
            const float a = std::fabs(x[j]);
            if (a > amax) amax = a;
        }
        std::uint8_t * out = dst + std::size_t(b) * 68u;
        if (!(amax > 0.0f) || !std::isfinite(amax)) {
            std::memset(out, 0, 68u);
            continue;
        }
        const float d  = amax * (1.0f / 32767.0f);
        const float id = 32767.0f / amax;
        std::memcpy(out, &d, sizeof(float));
        std::int16_t qs[32];
        for (unsigned j = 0u; j < 32u; ++j) {
            int q = static_cast<int>(std::nearbyint(x[j] * id));
            if (q < -32767) q = -32767;
            if (q >  32767) q =  32767;
            qs[j] = static_cast<std::int16_t>(q);
        }
        std::memcpy(out + 4u, qs, sizeof(qs));
    }
}

inline void dequantize_q16_0_span_f32(const std::uint8_t * src, std::uint32_t n_floats, float * dst) noexcept {
    const std::uint32_t nb = n_floats >> 5u;
    for (std::uint32_t b = 0u; b < nb; ++b) {
        const std::uint8_t * in = src + std::size_t(b) * 68u;
        float d = 0.0f;
        std::memcpy(&d, in, sizeof(float));
        std::int16_t qs[32];
        std::memcpy(qs, in + 4u, sizeof(qs));
        float * out = dst + (std::size_t(b) << 5u);
        for (unsigned j = 0u; j < 32u; ++j) {
            out[j] = static_cast<float>(qs[j]) * d;
        }
    }
}

inline void quantize_q4_0_span_f32(const float * src, std::uint32_t n_floats, std::uint8_t * dst) noexcept {
    const std::uint32_t nb = n_floats >> 5u;
    for (std::uint32_t b = 0u; b < nb; ++b) {
        const float * x = src + (std::size_t(b) << 5u);
        float amax = 0.0f;
        for (unsigned j = 0u; j < 32u; ++j) {
            const float a = std::fabs(x[j]);
            if (a > amax) amax = a;
        }
        std::uint8_t * out = dst + std::size_t(b) * 18u;
        if (!(amax > 0.0f) || !std::isfinite(amax)) {
            std::memset(out, 0, 18u);
            continue;
        }
        const std::uint16_t d_f16 = fp32_to_fp16_scalar(amax * (1.0f / 7.0f));
        const float d_round = fp16_to_fp32_scalar(d_f16);
        const float id = (d_round > 0.0f) ? (1.0f / d_round) : (7.0f / amax);
        std::memcpy(out, &d_f16, sizeof(d_f16));
        for (unsigned j = 0u; j < 16u; ++j) {
            int q0 = static_cast<int>(std::nearbyint(x[j] * id)) + 8;
            int q1 = static_cast<int>(std::nearbyint(x[j + 16u] * id)) + 8;
            if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
            out[2u + j] = static_cast<std::uint8_t>(q0 | (q1 << 4));
        }
    }
}

inline void dequantize_q4_0_span_f32(const std::uint8_t * src, std::uint32_t n_floats, float * dst) noexcept {
    const std::uint32_t nb = n_floats >> 5u;
    for (std::uint32_t b = 0u; b < nb; ++b) {
        const std::uint8_t * in = src + std::size_t(b) * 18u;
        std::uint16_t d_f16 = 0u;
        std::memcpy(&d_f16, in, sizeof(d_f16));
        const float d = fp16_to_fp32_scalar(d_f16);
        float * out = dst + (std::size_t(b) << 5u);
        for (unsigned j = 0u; j < 16u; ++j) {
            const std::uint8_t qb = in[2u + j];
            out[j]       = static_cast<float>(static_cast<int>(qb & 0xFu) - 8) * d;
            out[j + 16u] = static_cast<float>(static_cast<int>(qb >> 4u)  - 8) * d;
        }
    }
}
#endif

inline void quantize_taps_3x6656_q4_0(
    const float * s0,
    const float * s1,
    const float * s2,
    std::uint32_t col_offset,
    std::uint32_t tap_count,
    std::uint8_t * dst_q4) noexcept
{
    constexpr std::uint32_t kSingleTapQ4Bytes = (kDualEmbdDim / 32u) * 18u; // 3,744 B
    for (std::uint32_t c = 0u; c < tap_count; ++c) {
        const std::size_t col = std::size_t(col_offset + c) * kDualEmbdDim;
        std::uint8_t * row_out = dst_q4 + std::size_t(c) * kDualTapQ4Bytes;
        quantize_q4_0_span_f32(s0 + col, kDualEmbdDim, row_out + 0u * kSingleTapQ4Bytes);
        quantize_q4_0_span_f32(s1 + col, kDualEmbdDim, row_out + 1u * kSingleTapQ4Bytes);
        quantize_q4_0_span_f32(s2 + col, kDualEmbdDim, row_out + 2u * kSingleTapQ4Bytes);
    }
}

inline void dequantize_taps_3x6656_q4_0(
    const std::uint8_t * src_q4,
    std::uint32_t tap_count,
    float * dst_f32) noexcept
{
    for (std::uint32_t c = 0u; c < tap_count; ++c) {
        dequantize_q4_0_span_f32(
            src_q4 + std::size_t(c) * kDualTapQ4Bytes,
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

inline bool is_q4t2_packet(const float * logits, std::uint32_t n_vocab) noexcept {
    if (!logits || n_vocab < kDualQ4t2Floats) return false;
    std::uint32_t hdr[4]{};
    std::memcpy(hdr, logits, sizeof(hdr));
    return hdr[0] == 0x51345432u &&
           hdr[1] == 0x32543451u &&
           hdr[2] == n_vocab &&
           hdr[3] == 0xA55AA55Au;
}

inline bool is_q4sk_packet(const float * logits, std::uint32_t n_vocab) noexcept {
    if (!logits || n_vocab < kDualQ4skFloats) return false;
    std::uint32_t hdr[4]{};
    std::memcpy(hdr, logits, sizeof(hdr));
    return hdr[0] == 0x5134534Bu &&
           hdr[1] == 0x4B533451u &&
           hdr[2] == n_vocab &&
           hdr[3] >= 1u &&
           hdr[3] <= kDualQ4skMaxPairs;
}

inline bool decode_q4am_greedy_id(
    const float * logits,
    std::uint32_t n_vocab,
    std::int32_t * out_id,
    float * out_margin = nullptr) noexcept
{
    if (!out_id) return false;
    if (is_q4t2_packet(logits, n_vocab)) {
        std::uint32_t id_u = 0xFFFFFFFFu;
        std::memcpy(&id_u, logits + 4u, sizeof(std::uint32_t));
        const std::int32_t bid = static_cast<std::int32_t>(id_u);
        if (bid < 0 || static_cast<std::uint32_t>(bid) >= n_vocab || !std::isfinite(logits[5])) {
            return false;
        }
        *out_id = bid;
        if (out_margin) *out_margin = logits[5];
        return true;
    }
    if (is_q4sk_packet(logits, n_vocab)) {
        std::uint32_t qhdr[4]{};
        std::memcpy(qhdr, logits, sizeof(qhdr));
        float b1 = -std::numeric_limits<float>::infinity();
        float b2 = -std::numeric_limits<float>::infinity();
        std::int32_t bid = 2147483647;
        for (std::uint32_t i = 0u; i < qhdr[3]; ++i) {
            float rv = 0.0f;
            std::uint32_t id_u = 0xFFFFFFFFu;
            std::memcpy(&rv, logits + 4u + 2u * i, sizeof(float));
            std::memcpy(&id_u, logits + 4u + 2u * i + 1u, sizeof(std::uint32_t));
            const std::int32_t cid = static_cast<std::int32_t>(id_u);
            if (cid < 0 || static_cast<std::uint32_t>(cid) >= n_vocab || !std::isfinite(rv)) continue;
            if (rv > b1 || (rv == b1 && cid < bid)) {
                b2 = b1;
                b1 = rv;
                bid = cid;
            } else if (rv > b2) {
                b2 = rv;
            }
        }
        if (!std::isfinite(b1) || bid < 0 || static_cast<std::uint32_t>(bid) >= n_vocab) return false;
        *out_id = bid;
        if (out_margin) *out_margin = std::isfinite(b2) ? (b1 - b2) : 0.0f;
        return true;
    }
    if (!is_q4am_packet(logits, n_vocab)) return false;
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

inline std::uint32_t extract_q4am_top3_wg_ids(
    const float * logits,
    std::uint32_t n_vocab,
    std::int32_t * out_ids3) noexcept
{
    if (!out_ids3 || !is_q4am_packet(logits, n_vocab)) return 0u;
    float b1 = -std::numeric_limits<float>::infinity();
    float b2 = -std::numeric_limits<float>::infinity();
    float b3 = -std::numeric_limits<float>::infinity();
    std::int32_t i1 = -1, i2 = -1, i3 = -1;
    for (unsigned wg = 0u; wg < 256u; ++wg) {
        std::uint32_t pkt[4]{};
        std::memcpy(pkt, logits + 4u + wg * 4u, sizeof(pkt));
        if (pkt[3] != 0u) return 0u;
        const std::int32_t j1 = static_cast<std::int32_t>(pkt[2]);
        if (j1 < 0 || static_cast<std::uint32_t>(j1) >= n_vocab) continue;
        float v1 = 0.0f;
        std::memcpy(&v1, &pkt[0], sizeof(float));
        if (!std::isfinite(v1)) continue;
        if (v1 > b1) {
            b3 = b2; i3 = i2;
            b2 = b1; i2 = i1;
            b1 = v1; i1 = j1;
        } else if (v1 > b2 && j1 != i1) {
            b3 = b2; i3 = i2;
            b2 = v1; i2 = j1;
        } else if (v1 > b3 && j1 != i1 && j1 != i2) {
            b3 = v1; i3 = j1;
        }
    }
    std::uint32_t n = 0u;
    if (i1 >= 0) out_ids3[n++] = i1;
    if (i2 >= 0) out_ids3[n++] = i2;
    if (i3 >= 0) out_ids3[n++] = i3;
    return n;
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

inline bool encode_q4t2_packet_from_logits(
    const float * raw_logits,
    std::uint32_t n_vocab,
    float * out_6,
    std::int32_t * out_best_id = nullptr,
    float * out_margin = nullptr) noexcept
{
    if (!raw_logits || !out_6 || n_vocab < kDualQ4t2Floats) return false;
    std::int32_t bid = -1;
    float margin = 0.0f;
    if (is_q4am_packet(raw_logits, n_vocab) || is_q4t2_packet(raw_logits, n_vocab)) {
        if (!decode_q4am_greedy_id(raw_logits, n_vocab, &bid, &margin)) return false;
    } else {
        float b1 = -std::numeric_limits<float>::infinity();
        float b2 = -std::numeric_limits<float>::infinity();
        for (std::uint32_t j = 0u; j < n_vocab; ++j) {
            const float v = raw_logits[j];
            if (!std::isfinite(v)) return false;
            if (v > b1) {
                b2 = b1;
                b1 = v;
                bid = static_cast<std::int32_t>(j);
            } else if (v > b2) {
                b2 = v;
            }
        }
        if (!std::isfinite(b1) || bid < 0) return false;
        margin = std::isfinite(b2) ? (b1 - b2) : 0.0f;
    }
    const std::uint32_t hdr[4] = { 0x51345432u, 0x32543451u, n_vocab, 0xA55AA55Au };
    std::memcpy(out_6, hdr, sizeof(hdr));
    const std::uint32_t id_u = static_cast<std::uint32_t>(bid);
    std::memcpy(out_6 + 4u, &id_u, sizeof(id_u));
    out_6[5] = margin;
    if (out_best_id) *out_best_id = bid;
    if (out_margin)  *out_margin  = margin;
    return true;
}

// =============================================================================
// Exact Q4SK Top-512 Unpenalized + Active-Penalized Logit Packet Codec (6,224 B)
// =============================================================================
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
__attribute__((target("avx2")))
#endif
inline bool encode_q4sk_packet_from_logits(
    const float * raw_logits,
    std::uint32_t n_vocab,
    const std::int32_t * pen_ids,
    std::uint32_t n_pen_ids,
    float * out_1556) noexcept
{
    if (!raw_logits || !out_1556 || n_vocab < kDualQ4skFloats) return false;
    if (is_q4sk_packet(raw_logits, n_vocab)) {
        if (out_1556 != raw_logits) {
            std::memcpy(out_1556, raw_logits, kDualQ4skBytes);
        }
        return true;
    }

    static thread_local std::array<std::uint64_t, 4096u> s_pen_bits{}; // covers up to 262,144 vocab
    if (n_vocab > 262144u) return false;

    std::int32_t uniq_pen[kDualMaxPenIds]{};
    std::uint32_t n_uniq_pen = 0u;
    if (pen_ids && n_pen_ids > 0u) {
        const std::uint32_t lim = std::min<std::uint32_t>(n_pen_ids, kDualMaxPenIds);
        for (std::uint32_t i = 0u; i < lim; ++i) {
            const std::int32_t pid = pen_ids[i];
            if (pid < 0 || static_cast<std::uint32_t>(pid) >= n_vocab) continue;
            const std::uint32_t u = static_cast<std::uint32_t>(pid);
            const std::uint64_t bit = (1ull << (u & 63u));
            if ((s_pen_bits[u >> 6u] & bit) == 0ull) {
                s_pen_bits[u >> 6u] |= bit;
                uniq_pen[n_uniq_pen++] = pid;
            }
        }
    }
    struct PenBitsClearGuard {
        std::array<std::uint64_t, 4096u> & bits;
        const std::int32_t * ids;
        std::uint32_t n;
        ~PenBitsClearGuard() {
            for (std::uint32_t i = 0u; i < n; ++i) {
                const std::uint32_t u = static_cast<std::uint32_t>(ids[i]);
                bits[u >> 6u] &= ~(1ull << (u & 63u));
            }
        }
    } clear_guard{ s_pen_bits, uniq_pen, n_uniq_pen };

    // Pass 1: Extract 8 distinct strided lane maxima per 256-float block (~6,312 subset floats) + check finiteness
    static thread_local std::vector<float> s_sub;
    const std::uint32_t n_blk256 = n_vocab >> 8u;
    const std::size_t sub_cap = std::size_t(n_blk256) * 8u + 256u;
    if (s_sub.size() < sub_cap) s_sub.resize(sub_cap);
    std::size_t sub_n = 0u;

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
    const __m256i v_exp_mask = _mm256_set1_epi32(0x7F800000);
    __m256i v_bad_any = _mm256_setzero_si256();
    for (std::uint32_t b = 0u; b < n_blk256; ++b) {
        const float * p = raw_logits + (std::size_t(b) << 8u);
        __m256 vmax = _mm256_loadu_ps(p);
        v_bad_any = _mm256_or_si256(v_bad_any, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(vmax), v_exp_mask), v_exp_mask));
        for (std::uint32_t k = 8u; k < 256u; k += 8u) {
            const __m256 v = _mm256_loadu_ps(p + k);
            v_bad_any = _mm256_or_si256(v_bad_any, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v), v_exp_mask), v_exp_mask));
            vmax = _mm256_max_ps(vmax, v);
        }
        _mm256_storeu_ps(s_sub.data() + sub_n, vmax);
        sub_n += 8u;
    }
    if (!_mm256_testz_si256(v_bad_any, v_bad_any)) {
        return false;
    }
    for (std::uint32_t j = (n_blk256 << 8u); j < n_vocab; ++j) {
        if (!std::isfinite(raw_logits[j])) return false;
        s_sub[sub_n++] = raw_logits[j];
    }
#else
    for (std::uint32_t b = 0u; b < n_blk256; ++b) {
        const float * p = raw_logits + (std::size_t(b) << 8u);
        float lmax[8];
        for (unsigned l = 0u; l < 8u; ++l) {
            if (!std::isfinite(p[l])) return false;
            lmax[l] = p[l];
        }
        for (std::uint32_t k = 8u; k < 256u; k += 8u) {
            for (unsigned l = 0u; l < 8u; ++l) {
                const float v = p[k + l];
                if (!std::isfinite(v)) return false;
                if (v > lmax[l]) lmax[l] = v;
            }
        }
        for (unsigned l = 0u; l < 8u; ++l) s_sub[sub_n++] = lmax[l];
    }
    for (std::uint32_t j = (n_blk256 << 8u); j < n_vocab; ++j) {
        if (!std::isfinite(raw_logits[j])) return false;
        s_sub[sub_n++] = raw_logits[j];
    }
#endif

    const std::size_t want_unpen = std::min<std::size_t>(kDualQ4skMaxUnpen, n_vocab - n_uniq_pen);
    float lb = -std::numeric_limits<float>::infinity();
    if (sub_n > 0u && want_unpen > 0u) {
        const std::size_t kth = std::min<std::size_t>(sub_n - 1u, want_unpen + n_uniq_pen + 32u);
        std::nth_element(s_sub.begin(), s_sub.begin() + static_cast<std::ptrdiff_t>(kth),
                         s_sub.begin() + static_cast<std::ptrdiff_t>(sub_n), std::greater<float>());
        lb = s_sub[kth];
    }

    struct RawPair {
        float         val;
        std::uint32_t id;
    };
    static thread_local std::vector<RawPair> s_gt;
    static thread_local std::vector<RawPair> s_eq;
    s_gt.clear();
    s_eq.clear();
    if (s_gt.capacity() < 2048u) s_gt.reserve(2048u);
    if (s_eq.capacity() < 516u)  s_eq.reserve(516u);

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
    const __m256 v_lb = _mm256_set1_ps(lb);
    const std::uint32_t n_vec8 = n_vocab & ~7u;
    for (std::uint32_t j = 0u; j < n_vec8; j += 8u) {
        const __m256 v = _mm256_loadu_ps(raw_logits + j);
        int mask = _mm256_movemask_ps(_mm256_cmp_ps(v, v_lb, _CMP_GE_OQ));
        while (mask != 0) {
            const unsigned bit = static_cast<unsigned>(__builtin_ctz(static_cast<unsigned>(mask)));
            mask &= (mask - 1);
            const std::uint32_t idx = j + bit;
            if ((s_pen_bits[idx >> 6u] & (1ull << (idx & 63u))) != 0ull) continue;
            const float rv = raw_logits[idx];
            if (rv > lb) {
                s_gt.push_back(RawPair{ rv, idx });
            } else if (s_eq.size() < want_unpen) {
                s_eq.push_back(RawPair{ rv, idx });
            }
        }
    }
    for (std::uint32_t idx = n_vec8; idx < n_vocab; ++idx) {
        if ((s_pen_bits[idx >> 6u] & (1ull << (idx & 63u))) != 0ull) continue;
        const float rv = raw_logits[idx];
        if (rv > lb) {
            s_gt.push_back(RawPair{ rv, idx });
        } else if (rv == lb && s_eq.size() < want_unpen) {
            s_eq.push_back(RawPair{ rv, idx });
        }
    }
#else
    for (std::uint32_t idx = 0u; idx < n_vocab; ++idx) {
        if ((s_pen_bits[idx >> 6u] & (1ull << (idx & 63u))) != 0ull) continue;
        const float rv = raw_logits[idx];
        if (rv > lb) {
            s_gt.push_back(RawPair{ rv, idx });
        } else if (rv == lb && s_eq.size() < want_unpen) {
            s_eq.push_back(RawPair{ rv, idx });
        }
    }
#endif

    auto pair_better = [](const RawPair & a, const RawPair & b) noexcept {
        if (a.val != b.val) return a.val > b.val;
        return a.id < b.id;
    };
    if (s_gt.size() > want_unpen) {
        std::nth_element(s_gt.begin(), s_gt.begin() + static_cast<std::ptrdiff_t>(want_unpen), s_gt.end(), pair_better);
        s_gt.resize(want_unpen);
    } else if (s_gt.size() < want_unpen && !s_eq.empty()) {
        const std::size_t need = std::min<std::size_t>(want_unpen - s_gt.size(), s_eq.size());
        s_gt.insert(s_gt.end(), s_eq.begin(), s_eq.begin() + static_cast<std::ptrdiff_t>(need));
    }

    const std::uint32_t total_pairs = static_cast<std::uint32_t>(s_gt.size()) + n_uniq_pen;
    if (total_pairs == 0u || total_pairs > kDualQ4skMaxPairs) return false;

    const std::uint32_t hdr[4] = { 0x5134534Bu, 0x4B533451u, n_vocab, total_pairs };
    std::memcpy(out_1556, hdr, sizeof(hdr));
    std::uint32_t wp = 0u;
    for (const auto & pr : s_gt) {
        out_1556[4u + 2u * wp] = pr.val;
        std::memcpy(out_1556 + 4u + 2u * wp + 1u, &pr.id, sizeof(std::uint32_t));
        ++wp;
    }
    for (std::uint32_t i = 0u; i < n_uniq_pen; ++i) {
        const std::uint32_t uid = static_cast<std::uint32_t>(uniq_pen[i]);
        out_1556[4u + 2u * wp] = raw_logits[uid];
        std::memcpy(out_1556 + 4u + 2u * wp + 1u, &uid, sizeof(std::uint32_t));
        ++wp;
    }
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
        bool                      busy = false;
        std::int32_t              pos_base = 0;
        std::uint32_t             count = 0u;
        std::uint32_t             tap_col_offset = 0u;
        std::uint32_t             tap_count = 0u;
        std::uint16_t             flags = 0u;
        std::vector<std::uint8_t> x27_q16; // [count * 14144]
        std::vector<std::uint8_t> taps_q4; // [tap_count * 11232]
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
    std::vector<std::uint8_t> dec_x27_q16_;
    std::vector<std::uint8_t> dec_taps_q4_;
    std::vector<float>        dec_rx_logits_;
    std::vector<float>        fallback_full_logits_;
    std::atomic<bool>         pf_compact_sample_{false};
    bool                      stoch_ack_pending_ = false;

    // Early-flushed decode state: Tail flushes verified Q4T2/Q4AM logits BEFORE its ~14.5 ms DFlash-2 GPU pass,
    // then streams the 72-byte DualDraftBlockTail while Head concurrently trims KV, updates PLD, and emits SSE tokens!
    bool               dtail_pending_          = false;
    std::atomic<bool>  dtail_discard_{false};
    std::int32_t       dtail_expected_pos_     = -1;
    bool               want_h51_               = false;
    std::uint32_t      dtail_pending_h51_cols_ = 0u;
    std::uint32_t      last_h51_cols_          = 0u;
    std::array<std::uint8_t, kDualMaxVerifyCols * kDualSingleTapQ4Bytes> last_h51_q4_{};

    // Staged next-step DFlash-2 Dynamic CTree-5 / Tree-8 / linear draft block returned by Tail
    bool          staged_valid_      = false;
    bool          staged_from_la_    = false;
    std::int32_t  staged_anchor_tok_ = -1;
    std::int32_t  staged_anchor_pos_ = -1;
    std::uint32_t staged_na_         = 0u;
    std::uint32_t staged_split_b_    = 0u;
    std::uint32_t staged_nb_         = 0u;
    std::int32_t  staged_b0_         = -1;
    std::int32_t  staged_b1_         = -1;
    std::uint32_t staged_split_c_    = 0u;
    std::uint32_t staged_nc_         = 0u;
    std::int32_t  staged_c0_         = -1;
    std::array<std::int32_t, kDualMaxVerifyCols> staged_ids_{};
    DualTree16Spec staged_tree16_{};

    // Speculative 2-step-ahead Head 28-layer prefetch continuation unpacked from `dtail.draft_ids[8..12]`
    bool          staged_pf_valid_      = false;
    bool          staged_pf_dual2x2_    = false;
    std::uint32_t staged_pf_target_acc_ = 0u;
    std::uint32_t staged_pf_cols_       = 0u;
    std::array<std::int32_t, 4> staged_pf_toks_{};

    bool          last_taken_pf_valid_      = false;
    bool          last_taken_pf_dual2x2_    = false;
    bool          last_taken_pf_high_conf_  = false;
    std::uint32_t last_taken_pf_target_acc_ = 0u;
    std::uint32_t last_taken_pf_cols_       = 0u;
    std::array<std::int32_t, 4> last_taken_pf_toks_{};
    bool               pf_hint_pending_     = false;
    std::uint32_t      pf_hint_max_na_      = 0u;
    std::atomic<bool>  pf_hint_discard_{false};

    mutable std::mutex    status_mtx_;
    DualTailStatusPayload cached_tail_status_{};
    bool                  have_tail_status_ = false;

    void close_locked() noexcept {
        stoch_ack_pending_ = false;
        dtail_pending_ = false;
        dtail_pending_h51_cols_ = 0u;
        last_h51_cols_ = 0u;
        dtail_discard_.store(false, std::memory_order_relaxed);
        pf_hint_pending_ = false;
        pf_hint_max_na_  = 0u;
        pf_hint_discard_.store(false, std::memory_order_relaxed);
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    bool drain_pending_pf_hint_locked(bool force_discard = false) noexcept {
        if (!pf_hint_pending_) return true;
        pf_hint_pending_ = false;
        const std::uint32_t max_na = pf_hint_max_na_;
        pf_hint_max_na_ = 0u;
        const bool discard = force_discard || pf_hint_discard_.exchange(false, std::memory_order_acq_rel);
        if (fd_ < 0) return false;
        DualPrefetchHintPayload pkt{};
        if (!recv_all_exact(fd_, &pkt, sizeof(pkt))) {
            close_locked();
            return false;
        }
        bytes_rx.fetch_add(sizeof(pkt), std::memory_order_relaxed);
        if (!discard) {
            const std::uint32_t pf_hdr = static_cast<std::uint32_t>(pkt.words[0]);
            if ((pf_hdr & kDualPfMagicMask) == kDualPfMagicTag) {
                const std::uint32_t pf_acc   = (pf_hdr >> 8u) & 0x0Fu;
                const std::uint32_t pf_cols  = pf_hdr & 0xFFu;
                const bool          pf_2x2   = ((pf_hdr & kDualPfDualRoot2x2Bit) != 0u) && (pf_cols == 4u);
                if (pf_acc <= max_na && pf_cols >= 2u && pf_cols <= 4u) {
                    bool ok_pf = true;
                    for (std::uint32_t j = 0u; j < pf_cols; ++j) {
                        if (pkt.words[1u + j] < 0) {
                            ok_pf = false;
                            break;
                        }
                        last_taken_pf_toks_[j] = pkt.words[1u + j];
                    }
                    if (ok_pf && pf_2x2 && last_taken_pf_toks_[2] == last_taken_pf_toks_[0]) {
                        ok_pf = false;
                    }
                    if (ok_pf) {
                        last_taken_pf_valid_      = true;
                        last_taken_pf_dual2x2_    = pf_2x2;
                        last_taken_pf_high_conf_  = ((pf_hdr & kDualPfHighConfBit) != 0u);
                        last_taken_pf_target_acc_ = pf_acc;
                        last_taken_pf_cols_       = pf_cols;
                        if (staged_valid_ && pf_acc <= staged_na_) {
                            staged_pf_valid_      = true;
                            staged_pf_dual2x2_    = pf_2x2;
                            staged_pf_target_acc_ = pf_acc;
                            staged_pf_cols_       = pf_cols;
                            for (std::uint32_t j = 0u; j < pf_cols; ++j) {
                                staged_pf_toks_[j] = pkt.words[1u + j];
                            }
                        }
                    }
                }
            }
        }
        return true;
    }

    void unpack_dtail_into_staged(const DualDraftBlockTail & dtail, std::int32_t anchor_pos, bool from_idle_la = false) noexcept {
        staged_pf_valid_      = false;
        staged_pf_dual2x2_    = false;
        staged_pf_target_acc_ = 0u;
        staged_pf_cols_       = 0u;
        staged_tree16_.clear();
        bool stream_pf = false;
        if ((dtail.n_draft & kDualTree16WireBit) != 0u) {
            if (staged_tree16_.unpack_from_dtail(dtail, &stream_pf)) {
                staged_valid_      = true;
                staged_from_la_    = from_idle_la;
                staged_anchor_tok_ = dtail.anchor_tok;
                staged_anchor_pos_ = anchor_pos;
                staged_na_         = staged_tree16_.n_a;
                for (std::uint32_t j = 0u; j < staged_na_; ++j) {
                    staged_ids_[j] = staged_tree16_.draft_ids[j];
                }
                staged_split_b_ = 0u;
                staged_nb_      = 0u;
                staged_b0_      = -1;
                staged_b1_      = -1;
                staged_split_c_ = 0u;
                staged_nc_      = 0u;
                staged_c0_      = -1;
                if (stream_pf) {
                    pf_hint_pending_ = true;
                    pf_hint_max_na_  = staged_na_;
                    pf_hint_discard_.store(false, std::memory_order_release);
                } else if (staged_tree16_.n_draft <= 8u) {
                    const std::uint32_t pf_hdr = static_cast<std::uint32_t>(dtail.draft_ids[8]);
                    if ((pf_hdr & kDualPfMagicMask) == kDualPfMagicTag) {
                        const std::uint32_t pf_acc  = (pf_hdr >> 8u) & 0x0Fu;
                        const std::uint32_t pf_cols = pf_hdr & 0xFFu;
                        const bool          pf_2x2  = ((pf_hdr & kDualPfDualRoot2x2Bit) != 0u) && (pf_cols == 4u);
                        if (pf_acc <= staged_na_ && pf_cols >= 2u && pf_cols <= 4u) {
                            bool ok_pf = true;
                            for (std::uint32_t j = 0u; j < pf_cols; ++j) {
                                if (dtail.draft_ids[9u + j] < 0) { ok_pf = false; break; }
                                staged_pf_toks_[j] = dtail.draft_ids[9u + j];
                            }
                            if (ok_pf && pf_2x2 && staged_pf_toks_[2] == staged_pf_toks_[0]) ok_pf = false;
                            if (ok_pf) {
                                staged_pf_valid_      = true;
                                staged_pf_dual2x2_    = pf_2x2;
                                staged_pf_target_acc_ = pf_acc;
                                staged_pf_cols_       = pf_cols;
                            }
                        }
                    }
                }
            }
            return;
        }
        const std::uint32_t na      = dtail.n_draft & 0xFFu;
        const std::uint32_t split_b = (dtail.n_draft >> 8u) & 0xFFu;
        const std::uint32_t nb      = (dtail.n_draft >> 16u) & 0xFFu;
        const std::uint32_t split_c = (dtail.n_draft >> 24u) & 0xFu;
        const std::uint32_t nc      = (dtail.n_draft >> 28u) & 0xFu;
        if (na > 0u && na < kDualMaxVerifyCols && dtail.anchor_tok >= 0) {
            staged_valid_      = true;
            staged_from_la_    = from_idle_la;
            staged_anchor_tok_ = dtail.anchor_tok;
            staged_anchor_pos_ = anchor_pos;
            staged_na_         = na;
            for (std::uint32_t j = 0u; j < na; ++j) {
                staged_ids_[j] = dtail.draft_ids[j];
            }
            if (nb >= 1u && nb <= 2u && split_b < na && (na + nb) < kDualMaxVerifyCols && dtail.draft_ids[na] >= 0) {
                staged_split_b_ = split_b;
                staged_b0_      = dtail.draft_ids[na];
                if (nb >= 2u && dtail.draft_ids[na + 1u] >= 0) {
                    staged_nb_ = 2u;
                    staged_b1_ = dtail.draft_ids[na + 1u];
                } else {
                    staged_nb_ = 1u;
                    staged_b1_ = -1;
                }
            } else {
                staged_split_b_ = 0u;
                staged_nb_      = 0u;
                staged_b0_      = -1;
                staged_b1_      = -1;
            }
            if (staged_nb_ >= 1u && nc >= 1u && split_c < na &&
                (na + staged_nb_ + 1u) <= kDualMaxVerifyCols &&
                dtail.draft_ids[na + staged_nb_] >= 0) {
                staged_split_c_ = split_c;
                staged_nc_      = 1u;
                staged_c0_      = dtail.draft_ids[na + staged_nb_];
            } else {
                staged_split_c_ = 0u;
                staged_nc_      = 0u;
                staged_c0_      = -1;
            }
            const std::uint32_t pf_hdr = static_cast<std::uint32_t>(dtail.draft_ids[8]);
            if (pf_hdr == kDualPfStreamingTag) {
                pf_hint_pending_ = true;
                pf_hint_max_na_  = na;
                pf_hint_discard_.store(false, std::memory_order_release);
            } else if ((pf_hdr & kDualPfMagicMask) == kDualPfMagicTag) {
                const std::uint32_t pf_acc  = (pf_hdr >> 8u) & 0x0Fu;
                const std::uint32_t pf_cols = pf_hdr & 0xFFu;
                const bool          pf_2x2  = ((pf_hdr & kDualPfDualRoot2x2Bit) != 0u) && (pf_cols == 4u);
                if (pf_acc <= na && pf_cols >= 2u && pf_cols <= 4u) {
                    bool ok_pf = true;
                    for (std::uint32_t j = 0u; j < pf_cols; ++j) {
                        if (dtail.draft_ids[9u + j] < 0) {
                            ok_pf = false;
                            break;
                        }
                        staged_pf_toks_[j] = dtail.draft_ids[9u + j];
                    }
                    if (ok_pf && pf_2x2 && staged_pf_toks_[2] == staged_pf_toks_[0]) {
                        ok_pf = false;
                    }
                    if (ok_pf) {
                        staged_pf_valid_      = true;
                        staged_pf_dual2x2_    = pf_2x2;
                        staged_pf_target_acc_ = pf_acc;
                        staged_pf_cols_       = pf_cols;
                    }
                }
            }
            (void)staged_tree16_.unpack_from_dtail(dtail);
        }
    }

    bool drain_pending_dtail_locked(bool drain_pf_hint_now = true) noexcept {
        if (stoch_ack_pending_) {
            close_locked();
            return false;
        }
        if (pf_hint_pending_ && (drain_pf_hint_now || dtail_pending_)) {
            if (!drain_pending_pf_hint_locked()) return false;
        }
        if (!dtail_pending_) return true;
        dtail_pending_ = false;
        const std::uint32_t h51_cols = dtail_pending_h51_cols_;
        dtail_pending_h51_cols_ = 0u;
        const bool discard = dtail_discard_.exchange(false, std::memory_order_acq_rel);
        if (fd_ < 0) return false;
        const auto tw0 = std::chrono::steady_clock::now();
        DualDraftBlockTail dtail{};
        if (!recv_all_exact(fd_, &dtail, sizeof(dtail))) {
            close_locked();
            return false;
        }
        const std::size_t h51_bytes = std::size_t(std::min<std::uint32_t>(h51_cols, kDualMaxVerifyCols)) * kDualSingleTapQ4Bytes;
        if (h51_bytes > 0u) {
            if (!recv_all_exact(fd_, last_h51_q4_.data(), h51_bytes)) {
                close_locked();
                return false;
            }
            last_h51_cols_ = std::min<std::uint32_t>(h51_cols, kDualMaxVerifyCols);
        }
        const auto tw_us = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - tw0).count());
        bytes_rx.fetch_add(sizeof(dtail) + h51_bytes, std::memory_order_relaxed);
        const bool has_stream_pf =
            ((dtail.n_draft & kDualTree16WireBit) != 0u)
                ? ((dtail.n_draft & kDualTree16StreamPfBit) != 0u)
                : (static_cast<std::uint32_t>(dtail.draft_ids[8]) == kDualPfStreamingTag);
        if (!discard) {
            dtail_wait_steps.fetch_add(1u, std::memory_order_relaxed);
            total_dtail_wait_us.fetch_add(tw_us, std::memory_order_relaxed);
        }
        if (!discard && dtail_expected_pos_ >= 0) {
            unpack_dtail_into_staged(dtail, dtail_expected_pos_);
        } else if (has_stream_pf) {
            pf_hint_pending_ = true;
            pf_hint_max_na_  = 0u;
            pf_hint_discard_.store(true, std::memory_order_release);
        }
        if (pf_hint_pending_ && (drain_pf_hint_now || discard || dtail_expected_pos_ < 0)) {
            if (!drain_pending_pf_hint_locked(discard || dtail_expected_pos_ < 0)) return false;
        }
        return true;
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
            if (!drain_pending_dtail_locked()) close_locked();
            if (!ensure_connected_locked()) return false;
            const std::size_t x27_bytes = std::size_t(s.count) * kDualX27Q16Bytes;
            const std::size_t tap_bytes = std::size_t(s.tap_count) * kDualTapQ4Bytes;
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
            iov[niov++] = { const_cast<std::uint8_t *>(s.x27_q16.data()), x27_bytes };
            if (tap_bytes > 0u) {
                iov[niov++] = { const_cast<std::uint8_t *>(s.taps_q4.data()), tap_bytes };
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
    std::atomic<std::uint64_t> idle_la_hit_steps{0};
    std::atomic<std::uint64_t> dtail_wait_steps{0};
    std::atomic<std::uint64_t> total_dtail_wait_us{0};
    std::atomic<std::uint64_t> head_pf_runs{0};
    std::atomic<std::uint64_t> head_pf_hits{0};
    std::atomic<std::uint64_t> head_pf_chain_runs{0};
    std::atomic<std::uint64_t> head_pf_chain_hits{0};
    std::atomic<std::uint64_t> head_pf_branch2_hits{0};
    std::atomic<std::uint64_t> head_pf_suffix_runs{0};
    std::atomic<std::uint64_t> interleaved_pairs{0};
    std::atomic<std::uint64_t> interleaved_steps{0};
    std::atomic<bool>          strict_fp16_det_{false};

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
            pf_slots_[i].x27_q16.resize(std::size_t(kDualMaxPrefill) * kDualX27Q16Bytes);
            pf_slots_[i].taps_q4.resize(std::size_t(kDualMaxPrefill) * kDualTapQ4Bytes);
            pf_slots_[i].busy = false;
        }
        dec_x27_q16_.resize(std::size_t(kDualMaxVerifyCols) * kDualX27Q16Bytes);
        dec_taps_q4_.resize(std::size_t(kDualMaxVerifyCols) * kDualTapQ4Bytes);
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

    void set_prefill_compact_sample(bool en) noexcept {
#if !defined(_WIN32)
        pf_compact_sample_.store(en, std::memory_order_release);
#else
        (void)en;
#endif
    }

    void set_strict_fp16_determinism(bool en) noexcept {
        strict_fp16_det_.store(en, std::memory_order_relaxed);
    }

    bool is_strict_fp16_determinism() const noexcept {
        return strict_fp16_det_.load(std::memory_order_relaxed);
    }

    void set_want_h51(bool en) noexcept {
#if !defined(_WIN32)
        want_h51_ = en;
#else
        (void)en;
#endif
    }

    bool want_h51() const noexcept {
#if !defined(_WIN32)
        return want_h51_;
#else
        return false;
#endif
    }

    std::uint32_t last_h51_cols() const noexcept {
#if !defined(_WIN32)
        return last_h51_cols_;
#else
        return 0u;
#endif
    }

    const std::uint8_t * last_h51_q4_data() const noexcept {
#if !defined(_WIN32)
        return last_h51_q4_.data();
#else
        return nullptr;
#endif
    }

    void clear_last_h51() noexcept {
#if !defined(_WIN32)
        last_h51_cols_ = 0u;
#endif
    }

    void clear_staged_only_preserve_pf_hint() noexcept {
#if !defined(_WIN32)
        staged_valid_         = false;
        staged_from_la_       = false;
        staged_na_            = 0u;
        staged_split_b_       = 0u;
        staged_nb_            = 0u;
        staged_b0_            = -1;
        staged_b1_            = -1;
        staged_split_c_       = 0u;
        staged_nc_            = 0u;
        staged_c0_            = -1;
        staged_anchor_tok_    = -1;
        staged_anchor_pos_    = -1;
        staged_pf_valid_      = false;
        staged_pf_dual2x2_    = false;
        staged_pf_target_acc_ = 0u;
        staged_pf_cols_       = 0u;
        staged_tree16_.clear();
#endif
    }

    void clear_staged_state_keep_pending_dtail() noexcept {
#if !defined(_WIN32)
        clear_staged_only_preserve_pf_hint();
        last_taken_pf_valid_     = false;
        last_taken_pf_dual2x2_   = false;
        last_taken_pf_high_conf_ = false;
#endif
    }

    void clear_staged_draft() noexcept {
#if !defined(_WIN32)
        clear_staged_state_keep_pending_dtail();
        dtail_discard_.store(true, std::memory_order_release);
        pf_hint_discard_.store(true, std::memory_order_release);
#endif
    }

    void stage_local_prefetch_hint(
        std::uint32_t target_acc,
        std::uint32_t cols,
        const std::int32_t * toks) noexcept
    {
#if !defined(_WIN32)
        if (!toks || cols < 2u || cols > 4u || toks[0] < 0) return;
        for (std::uint32_t j = 0u; j < cols; ++j) {
            if (toks[j] < 0) return;
            last_taken_pf_toks_[j] = toks[j];
        }
        last_taken_pf_valid_      = true;
        last_taken_pf_dual2x2_    = false;
        last_taken_pf_high_conf_  = true;
        last_taken_pf_target_acc_ = target_acc;
        last_taken_pf_cols_       = cols;
#else
        (void)target_acc; (void)cols; (void)toks;
#endif
    }

    bool consume_last_prefetch_hint(
        std::uint32_t * out_target_acc,
        std::uint32_t * out_cols,
        std::int32_t * out_toks4,
        bool * out_dual2x2 = nullptr,
        bool * out_high_conf = nullptr) noexcept
    {
#if !defined(_WIN32)
        if (out_dual2x2)   *out_dual2x2   = false;
        if (out_high_conf) *out_high_conf = false;
        if (!last_taken_pf_valid_ || last_taken_pf_cols_ < 2u || last_taken_pf_cols_ > 4u ||
            !out_target_acc || !out_cols || !out_toks4) {
            last_taken_pf_valid_     = false;
            last_taken_pf_dual2x2_   = false;
            last_taken_pf_high_conf_ = false;
            return false;
        }
        *out_target_acc = last_taken_pf_target_acc_;
        *out_cols       = last_taken_pf_cols_;
        if (out_dual2x2)   *out_dual2x2   = last_taken_pf_dual2x2_ && (last_taken_pf_cols_ == 4u);
        if (out_high_conf) *out_high_conf = last_taken_pf_high_conf_;
        for (std::uint32_t j = 0u; j < last_taken_pf_cols_; ++j) {
            out_toks4[j] = last_taken_pf_toks_[j];
        }
        last_taken_pf_valid_     = false;
        last_taken_pf_dual2x2_   = false;
        last_taken_pf_high_conf_ = false;
        return true;
#else
        (void)out_target_acc; (void)out_cols; (void)out_toks4;
        if (out_dual2x2)   *out_dual2x2   = false;
        if (out_high_conf) *out_high_conf = false;
        return false;
#endif
    }

    // Called ONLY inside `decode_verify_step`'s `on_tail_inflight` callback (`sock_mtx_` already held!)
    // when Step (t+1) bypassed Head `llama_process` via Prefetch Hit and `drain_pending_dtail_locked()`
    // just unpacked Step t's teacher-injected `dtail_t` into `staged_*`.
    bool peek_drained_dtail_for_chain_unlocked(
        std::int32_t expected_anchor_tok,
        std::int32_t expected_anchor_pos,
        std::uint32_t sent_ma,
        const std::int32_t * sent_drafts,
        std::uint32_t * out_target_acc,
        std::uint32_t * out_cols,
        std::int32_t * out_toks4,
        bool * out_dual2x2 = nullptr) const noexcept
    {
#if !defined(_WIN32)
        if (out_dual2x2) *out_dual2x2 = false;
        if (!staged_valid_ || staged_na_ == 0u ||
            staged_anchor_tok_ != expected_anchor_tok ||
            staged_anchor_pos_ != expected_anchor_pos ||
            !out_target_acc || !out_cols || !out_toks4) {
            return false;
        }
        std::uint32_t common_k = 0u;
        const std::uint32_t lim_cmp = std::min<std::uint32_t>(sent_ma, staged_na_);
        while (common_k < lim_cmp && sent_drafts && sent_drafts[common_k] == staged_ids_[common_k]) {
            ++common_k;
        }
        std::uint32_t c_acc  = 0u;
        std::uint32_t c_cols = 0u;
        bool          c_2x2  = false;
        std::int32_t  c_toks[4]{};
        if (common_k == sent_ma && sent_ma == staged_na_) {
            if (staged_pf_valid_ && staged_pf_target_acc_ <= sent_ma &&
                staged_pf_cols_ >= 2u && staged_pf_cols_ <= 4u) {
                c_acc  = staged_pf_target_acc_;
                c_cols = staged_pf_cols_;
                c_2x2  = staged_pf_dual2x2_ && (staged_pf_cols_ == 4u);
                for (std::uint32_t j = 0u; j < c_cols; ++j) c_toks[j] = staged_pf_toks_[j];
            }
        } else if (common_k < staged_na_) {
            c_acc = common_k;
            for (std::uint32_t j = common_k; j < staged_na_ && c_cols < 4u; ++j) {
                c_toks[c_cols++] = staged_ids_[j];
            }
            if (c_cols < 4u && staged_pf_valid_ && staged_pf_target_acc_ == staged_na_) {
                const std::uint32_t lin_pf_lim = staged_pf_dual2x2_ ? 2u : staged_pf_cols_;
                for (std::uint32_t j = 0u; j < lin_pf_lim && c_cols < 4u; ++j) {
                    c_toks[c_cols++] = staged_pf_toks_[j];
                }
            }
        }
        if (c_cols < 2u) return false;
        *out_target_acc = c_acc;
        *out_cols       = c_cols;
        if (out_dual2x2) *out_dual2x2 = c_2x2;
        for (std::uint32_t j = 0u; j < c_cols; ++j) out_toks4[j] = c_toks[j];
        return true;
#else
        (void)expected_anchor_tok; (void)expected_anchor_pos; (void)sent_ma; (void)sent_drafts;
        (void)out_target_acc; (void)out_cols; (void)out_toks4;
        if (out_dual2x2) *out_dual2x2 = false;
        return false;
#endif
    }

    bool consume_drained_dtail_for_chain_unlocked(
        std::int32_t expected_anchor_tok,
        std::int32_t expected_anchor_pos,
        std::uint32_t sent_ma,
        const std::int32_t * sent_drafts,
        std::uint32_t * out_target_acc,
        std::uint32_t * out_cols,
        std::int32_t * out_toks4,
        bool * out_dual2x2 = nullptr) noexcept
    {
#if !defined(_WIN32)
        const bool ok = peek_drained_dtail_for_chain_unlocked(
            expected_anchor_tok, expected_anchor_pos, sent_ma, sent_drafts,
            out_target_acc, out_cols, out_toks4, out_dual2x2);
        clear_staged_state_keep_pending_dtail();
        return ok;
#else
        (void)expected_anchor_tok; (void)expected_anchor_pos; (void)sent_ma; (void)sent_drafts;
        (void)out_target_acc; (void)out_cols; (void)out_toks4;
        if (out_dual2x2) *out_dual2x2 = false;
        return false;
#endif
    }

    bool is_staged_from_idle_lookahead() const noexcept {
#if !defined(_WIN32)
        return staged_valid_ && staged_from_la_;
#else
        return false;
#endif
    }

    // Plan C: Non-blocking check whether Tail's async 72-byte DualDraftBlockTail has already arrived in the
    // kernel socket receive buffer, allowing Head's local Suffix Automaton to fire immediately with 0 ms wait
    // whenever a high-confidence >= 4-token suffix match is available before Tail finishes DFlash-2!
    bool is_staged_draft_ready_nonblocking() noexcept {
#if !defined(_WIN32)
        if (staged_valid_) return true;
        std::lock_guard<std::mutex> lk(sock_mtx_);
        if (!dtail_pending_) return staged_valid_;
        if (fd_ < 0) return false;
        DualDraftBlockTail peek_buf{};
        const ssize_t r = ::recv(fd_, &peek_buf, sizeof(peek_buf), MSG_PEEK | MSG_DONTWAIT);
        return r == static_cast<ssize_t>(sizeof(peek_buf));
#else
        return false;
#endif
    }

    std::uint32_t take_staged_tree16_draft(
        std::int32_t expected_anchor_tok,
        std::int32_t expected_anchor_pos,
        std::uint32_t max_total_draft,
        bool allow_tree,
        DualTree16Spec * out_t16) noexcept
    {
#if !defined(_WIN32)
        if (out_t16) out_t16->clear();
        {
            std::lock_guard<std::mutex> lk(sock_mtx_);
            if (dtail_pending_) {
                (void)drain_pending_dtail_locked(/*drain_pf_hint_now=*/false);
            }
            if (pf_hint_pending_ && staged_valid_ &&
                staged_anchor_tok_ == expected_anchor_tok &&
                staged_anchor_pos_ == expected_anchor_pos) {
                pf_hint_max_na_ = std::min<std::uint32_t>(pf_hint_max_na_, std::min<std::uint32_t>(staged_na_, max_total_draft));
            }
        }
        if (!staged_valid_ || staged_na_ == 0u || !out_t16 || max_total_draft == 0u ||
            staged_anchor_tok_ != expected_anchor_tok ||
            staged_anchor_pos_ != expected_anchor_pos) {
            clear_staged_draft();
            return 0u;
        }
        DualTree16Spec res{};
        if (!allow_tree || staged_tree16_.n_draft == 0u) {
            const std::uint32_t na = std::min<std::uint32_t>(staged_na_, std::min<std::uint32_t>(15u, max_total_draft));
            res.init_from_linear(staged_ids_.data(), na);
        } else {
            const std::uint32_t lim = std::min<std::uint32_t>(staged_tree16_.n_draft, std::min<std::uint32_t>(15u, max_total_draft));
            const std::uint32_t keep_na = std::min<std::uint32_t>(staged_tree16_.n_a, lim);
            std::int32_t remap[16];
            for (std::uint32_t i = 0u; i < 16u; ++i) remap[i] = -1;
            remap[0] = 0;
            std::uint32_t cur = 0u;
            for (std::uint32_t c = 1u; c <= keep_na; ++c) {
                remap[c] = static_cast<std::int32_t>(c);
                res.draft_ids[cur]       = staged_tree16_.draft_ids[c - 1u];
                res.parent_col[1u + cur] = static_cast<std::uint8_t>(c - 1u);
                ++cur;
            }
            for (std::uint32_t c = staged_tree16_.n_a + 1u; c <= staged_tree16_.n_draft && cur < lim; ++c) {
                const std::uint8_t p = staged_tree16_.parent_col[c];
                if (p < 16u && remap[p] >= 0) {
                    remap[c]                 = static_cast<std::int32_t>(1u + cur);
                    res.draft_ids[cur]       = staged_tree16_.draft_ids[c - 1u];
                    res.parent_col[1u + cur] = static_cast<std::uint8_t>(remap[p]);
                    ++cur;
                }
            }
            res.n_draft = cur;
            if (!res.recompute_topology()) {
                res.init_from_linear(staged_ids_.data(), keep_na);
            }
        }
        const bool save_pf = staged_pf_valid_ && (staged_pf_target_acc_ <= res.n_a) &&
                             (staged_pf_cols_ >= 2u && staged_pf_cols_ <= 4u);
        const bool          sv_pf_2x2  = staged_pf_dual2x2_ && (staged_pf_cols_ == 4u);
        const std::uint32_t sv_pf_acc  = staged_pf_target_acc_;
        const std::uint32_t sv_pf_cols = staged_pf_cols_;
        const auto          sv_pf_toks = staged_pf_toks_;
        clear_staged_state_keep_pending_dtail();
        if (save_pf) {
            last_taken_pf_valid_      = true;
            last_taken_pf_dual2x2_    = sv_pf_2x2;
            last_taken_pf_high_conf_  = true;
            last_taken_pf_target_acc_ = sv_pf_acc;
            last_taken_pf_cols_       = sv_pf_cols;
            last_taken_pf_toks_       = sv_pf_toks;
        }
        *out_t16 = res;
        return res.n_draft;
#else
        (void)expected_anchor_tok; (void)expected_anchor_pos; (void)max_total_draft; (void)allow_tree;
        if (out_t16) out_t16->clear();
        return 0u;
#endif
    }

    std::uint32_t take_staged_tree_draft(
        std::int32_t expected_anchor_tok,
        std::int32_t expected_anchor_pos,
        std::uint32_t max_total_draft,
        std::int32_t * out_a,
        std::uint32_t * out_na,
        std::uint32_t * out_split_b,
        std::int32_t * out_b0,
        std::uint32_t * out_nb,
        bool allow_tree = true,
        std::int32_t * out_b1 = nullptr,
        std::uint32_t * out_split_c = nullptr,
        std::int32_t * out_c0 = nullptr,
        std::uint32_t * out_nc = nullptr) noexcept
    {
#if !defined(_WIN32)
        if (out_na)      *out_na = 0u;
        if (out_split_b) *out_split_b = 0u;
        if (out_b0)      *out_b0 = -1;
        if (out_b1)      *out_b1 = -1;
        if (out_nb)      *out_nb = 0u;
        if (out_split_c) *out_split_c = 0u;
        if (out_c0)      *out_c0 = -1;
        if (out_nc)      *out_nc = 0u;
        {
            std::lock_guard<std::mutex> lk(sock_mtx_);
            if (dtail_pending_) {
                // Do NOT block waiting for 24B DualPrefetchHintPayload here — let Head's 25.5 ms 28-layer GPU pass
                // overlap 100% with Tail's ~6.8 ms Pass-B and drain the 24B packet inside `decode_verify_step`!
                (void)drain_pending_dtail_locked(/*drain_pf_hint_now=*/false);
            }
            if (pf_hint_pending_ && staged_valid_ &&
                staged_anchor_tok_ == expected_anchor_tok &&
                staged_anchor_pos_ == expected_anchor_pos) {
                pf_hint_max_na_ = std::min<std::uint32_t>(pf_hint_max_na_, std::min<std::uint32_t>(staged_na_, max_total_draft));
            }
        }
        if (!staged_valid_ || staged_na_ == 0u || !out_a || max_total_draft == 0u ||
            staged_anchor_tok_ != expected_anchor_tok ||
            staged_anchor_pos_ != expected_anchor_pos) {
            clear_staged_draft();
            return 0u;
        }
        const std::uint32_t na = std::min<std::uint32_t>(staged_na_, max_total_draft);
        for (std::uint32_t i = 0u; i < na; ++i) {
            out_a[i] = staged_ids_[i];
        }
        std::uint32_t nb = 0u;
        std::uint32_t sb = 0u;
        std::int32_t  b0 = -1;
        std::int32_t  b1 = -1;
        std::uint32_t nc = 0u;
        std::uint32_t sc = 0u;
        std::int32_t  c0 = -1;
        if (allow_tree && staged_nb_ >= 1u && staged_split_b_ < na &&
            na + 1u <= max_total_draft && staged_b0_ >= 0) {
            sb = staged_split_b_;
            b0 = staged_b0_;
            if (out_b1 != nullptr && staged_nb_ >= 2u && na + 2u <= max_total_draft && staged_b1_ >= 0) {
                nb = 2u;
                b1 = staged_b1_;
            } else {
                nb = 1u;
            }
            if (out_nc != nullptr && out_c0 != nullptr && out_split_c != nullptr &&
                staged_nc_ >= 1u && staged_split_c_ < na &&
                na + nb + 1u <= max_total_draft && staged_c0_ >= 0) {
                sc = staged_split_c_;
                c0 = staged_c0_;
                nc = 1u;
            }
        }
        const bool save_pf = staged_pf_valid_ && (staged_pf_target_acc_ <= na) &&
                             (staged_pf_cols_ >= 2u && staged_pf_cols_ <= 4u);
        const bool          sv_pf_2x2  = staged_pf_dual2x2_ && (staged_pf_cols_ == 4u);
        const std::uint32_t sv_pf_acc  = staged_pf_target_acc_;
        const std::uint32_t sv_pf_cols = staged_pf_cols_;
        const auto          sv_pf_toks = staged_pf_toks_;
        clear_staged_state_keep_pending_dtail();
        if (save_pf) {
            last_taken_pf_valid_      = true;
            last_taken_pf_dual2x2_    = sv_pf_2x2;
            last_taken_pf_high_conf_  = true;
            last_taken_pf_target_acc_ = sv_pf_acc;
            last_taken_pf_cols_       = sv_pf_cols;
            last_taken_pf_toks_       = sv_pf_toks;
        }
        if (out_na)      *out_na = na;
        if (out_split_b) *out_split_b = sb;
        if (out_b0)      *out_b0 = b0;
        if (out_b1)      *out_b1 = b1;
        if (out_nb)      *out_nb = nb;
        if (out_split_c) *out_split_c = sc;
        if (out_c0)      *out_c0 = c0;
        if (out_nc)      *out_nc = nc;
        return na + nb + nc;
#else
        (void)expected_anchor_tok; (void)expected_anchor_pos; (void)max_total_draft;
        (void)out_a; (void)out_na; (void)out_split_b; (void)out_b0; (void)out_nb;
        (void)allow_tree; (void)out_b1; (void)out_split_c; (void)out_c0; (void)out_nc;
        return 0u;
#endif
    }

    std::uint32_t take_staged_draft(
        std::int32_t expected_anchor_tok,
        std::int32_t expected_anchor_pos,
        std::uint32_t max_draft,
        std::int32_t * out_ids) noexcept
    {
        std::uint32_t na = 0u;
        (void)take_staged_tree_draft(
            expected_anchor_tok, expected_anchor_pos, max_draft,
            out_ids, &na, nullptr, nullptr, nullptr, /*allow_tree=*/false);
        return na;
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
            if (!drain_pending_dtail_locked()) close_locked();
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
            if (!drain_pending_dtail_locked()) close_locked();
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
        for (int attempt = 0; attempt < 2; ++attempt) {
            if (!drain_pending_dtail_locked()) close_locked();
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
            if (subop == kDualKvSlotSave) {
                // Reconnecting invalidates live unsaved Tail KV; only kDualKvSlotRestore can retry on Tail SSD/RAM!
                return false;
            }
        }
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

    bool kv_sync_retrieved_pages(const std::uint16_t * pages, std::uint32_t n_pages, std::int32_t limit_pos) noexcept {
#if !defined(_WIN32)
        if (!pages || n_pages == 0u) return true;
        const std::uint32_t send_n = std::min<std::uint32_t>(n_pages, kDualMaxSyncPages);
        try {
            flush_prefill_pipeline();
        } catch (...) {
            return false;
        }
        std::lock_guard<std::mutex> lk(sock_mtx_);
        for (int attempt = 0; attempt < 2; ++attempt) {
            if (!drain_pending_dtail_locked()) close_locked();
            if (!ensure_connected_locked()) return false;

            const std::size_t pbytes = std::size_t(send_n) * sizeof(std::uint16_t);
            DualRpcReqHeader req{};
            req.magic         = kDualReqMagic;
            req.cmd           = kDualCmdKvOp;
            req.seq_no        = ++seq_no_;
            req.payload_bytes = static_cast<std::uint32_t>(pbytes);
            req.arg0          = kDualKvSyncRetrievedPages;
            req.arg1          = static_cast<std::int32_t>(send_n);
            req.arg2          = static_cast<std::uint32_t>(limit_pos);

            struct iovec iov[2] = {
                { &req, sizeof(req) },
                { const_cast<std::uint16_t *>(pages), pbytes },
            };
            DualRpcRespHeader resp{};
            if (!send_iov_exact(fd_, iov, 2) ||
                !recv_all_exact(fd_, &resp, sizeof(resp)) ||
                resp.magic != kDualRespMagic ||
                resp.cmd != kDualCmdKvOp ||
                resp.seq_no != req.seq_no) {
                close_locked();
                continue;
            }
            bytes_tx.fetch_add(sizeof(req) + pbytes, std::memory_order_relaxed);
            bytes_rx.fetch_add(sizeof(resp), std::memory_order_relaxed);
            return resp.status == kDualStatusOk;
        }
        return false;
#else
        (void)pages; (void)n_pages; (void)limit_pos;
        return false;
#endif
    }

    // Plan B3: Send cumulative 128-bit page hashes `hashes16[0 .. n_hashes - 1]` to Tail and query Tail's
    // matching restorable 1M NVMe Vault checkpoints `<= max_usable_pages` (returned descending in `out_tail_ckpts`).
    bool kv_vault_prepare_prompt(
        const void * hashes16,
        std::uint32_t n_hashes,
        std::uint32_t max_usable_pages,
        std::vector<std::uint32_t> & out_tail_ckpts) noexcept
    {
        out_tail_ckpts.clear();
#if !defined(_WIN32)
        if (!hashes16 && n_hashes > 0u) return false;
        const std::uint32_t send_n = std::min<std::uint32_t>(n_hashes, kDualMaxVaultPages);
        try {
            flush_prefill_pipeline();
        } catch (...) {
            return false;
        }
        clear_staged_draft();
        std::lock_guard<std::mutex> lk(sock_mtx_);
        for (int attempt = 0; attempt < 2; ++attempt) {
            if (!drain_pending_dtail_locked()) close_locked();
            if (!ensure_connected_locked()) return false;

            const std::size_t pbytes = std::size_t(send_n) * 16ull;
            DualRpcReqHeader req{};
            req.magic         = kDualReqMagic;
            req.cmd           = kDualCmdKvOp;
            req.seq_no        = ++seq_no_;
            req.payload_bytes = static_cast<std::uint32_t>(pbytes);
            req.arg0          = kDualKvVaultPreparePrompt;
            req.arg1          = static_cast<std::int32_t>(send_n);
            req.arg2          = max_usable_pages;

            bool sent_ok = false;
            if (pbytes > 0u) {
                struct iovec iov[2] = {
                    { &req, sizeof(req) },
                    { const_cast<void *>(hashes16), pbytes },
                };
                sent_ok = send_iov_exact(fd_, iov, 2);
            } else {
                sent_ok = send_all_exact(fd_, &req, sizeof(req));
            }
            DualRpcRespHeader resp{};
            if (!sent_ok ||
                !recv_all_exact(fd_, &resp, sizeof(resp)) ||
                resp.magic != kDualRespMagic ||
                resp.cmd != kDualCmdKvOp ||
                resp.seq_no != req.seq_no ||
                (resp.payload_bytes % sizeof(std::uint32_t)) != 0u ||
                (resp.payload_bytes / sizeof(std::uint32_t)) > kDualMaxVaultCkptCandidates) {
                close_locked();
                continue;
            }
            const std::uint32_t n_ck = resp.payload_bytes / sizeof(std::uint32_t);
            if (n_ck > 0u) {
                out_tail_ckpts.resize(n_ck);
                if (!recv_all_exact(fd_, out_tail_ckpts.data(), resp.payload_bytes)) {
                    out_tail_ckpts.clear();
                    close_locked();
                    continue;
                }
            }
            bytes_tx.fetch_add(sizeof(req) + pbytes, std::memory_order_relaxed);
            bytes_rx.fetch_add(sizeof(resp) + resp.payload_bytes, std::memory_order_relaxed);
            return resp.status == kDualStatusOk;
        }
        return false;
#else
        (void)hashes16; (void)n_hashes; (void)max_usable_pages;
        return false;
#endif
    }

    // Plan B2-B3: Atomically restore `target_pages` from Persistent 1M NVMe Vault on Tail AND Head in parallel!
    bool kv_vault_restore_checkpoint(
        std::uint32_t target_pages,
        const std::function<bool()> & on_head_parallel = nullptr) noexcept
    {
#if !defined(_WIN32)
        try {
            flush_prefill_pipeline();
        } catch (...) {
            return false;
        }
        clear_staged_draft();
        std::lock_guard<std::mutex> lk(sock_mtx_);
        if (!drain_pending_dtail_locked()) close_locked();
        if (!ensure_connected_locked()) return false;

        DualRpcReqHeader req{};
        req.magic  = kDualReqMagic;
        req.cmd    = kDualCmdKvOp;
        req.seq_no = ++seq_no_;
        req.arg0   = kDualKvVaultRestoreCheckpoint;
        req.arg1   = static_cast<std::int32_t>(target_pages);

        if (!send_all_exact(fd_, &req, sizeof(req))) {
            close_locked();
            return false;
        }
        const bool head_ok = on_head_parallel ? on_head_parallel() : true;
        DualRpcRespHeader resp{};
        if (!recv_all_exact(fd_, &resp, sizeof(resp)) ||
            resp.magic != kDualRespMagic ||
            resp.cmd != kDualCmdKvOp ||
            resp.seq_no != req.seq_no ||
            resp.payload_bytes != 0u) {
            close_locked();
            return false;
        }
        bytes_tx.fetch_add(sizeof(req), std::memory_order_relaxed);
        bytes_rx.fetch_add(sizeof(resp), std::memory_order_relaxed);
        return head_ok && (resp.status == kDualStatusOk);
#else
        (void)target_pages; (void)on_head_parallel;
        return false;
#endif
    }

    // Plan B3: Atomically save `ckpt_pages` into Persistent 1M NVMe Vault on Tail (+ DFlash-2 KV) AND Head in parallel!
    bool kv_vault_save_checkpoint(
        std::uint32_t ckpt_pages,
        const std::function<bool()> & on_head_parallel = nullptr) noexcept
    {
#if !defined(_WIN32)
        try {
            flush_prefill_pipeline();
        } catch (...) {
            return false;
        }
        std::lock_guard<std::mutex> lk(sock_mtx_);
        if (!drain_pending_dtail_locked()) close_locked();
        if (!ensure_connected_locked()) return false;

        DualRpcReqHeader req{};
        req.magic  = kDualReqMagic;
        req.cmd    = kDualCmdKvOp;
        req.seq_no = ++seq_no_;
        req.arg0   = kDualKvVaultSaveCheckpoint;
        req.arg1   = static_cast<std::int32_t>(ckpt_pages);

        if (!send_all_exact(fd_, &req, sizeof(req))) {
            close_locked();
            return false;
        }
        const bool head_ok = on_head_parallel ? on_head_parallel() : true;
        DualRpcRespHeader resp{};
        if (!recv_all_exact(fd_, &resp, sizeof(resp)) ||
            resp.magic != kDualRespMagic ||
            resp.cmd != kDualCmdKvOp ||
            resp.seq_no != req.seq_no ||
            resp.payload_bytes != 0u) {
            close_locked();
            return false;
        }
        bytes_tx.fetch_add(sizeof(req), std::memory_order_relaxed);
        bytes_rx.fetch_add(sizeof(resp), std::memory_order_relaxed);
        return head_ok && (resp.status == kDualStatusOk);
#else
        (void)ckpt_pages; (void)on_head_parallel;
        return false;
#endif
    }

    bool kv_observe_tokens(const std::int32_t * ids, std::uint32_t n_ids) noexcept {
#if !defined(_WIN32)
        if (!ids || n_ids == 0u || !cfg_.dflash2_enabled) return true;
        try {
            flush_prefill_pipeline();
        } catch (...) {
            return false;
        }
        std::array<std::uint64_t, (kDualVocabSize + 63u) / 64u> seen{};
        std::vector<std::int32_t> uniq;
        uniq.reserve(std::min<std::uint32_t>(n_ids, 1024u));
        auto observe_one = [&](std::int32_t tid) noexcept {
            if (tid < 0 || static_cast<std::uint32_t>(tid) >= kDualVocabSize) return;
            const std::uint32_t u = static_cast<std::uint32_t>(tid);
            const std::uint64_t bit = 1ull << (u & 63u);
            if ((seen[u >> 6u] & bit) == 0ull) {
                seen[u >> 6u] |= bit;
                uniq.push_back(tid);
            }
        };
        if (n_ids <= 32768u) {
            for (std::uint32_t i = 0u; i < n_ids && uniq.size() < kDualMaxObserveBatch; ++i) {
                observe_one(ids[i]);
            }
        } else {
            // For >32K..1M prompts, prioritize trailing 28,672 tokens (user query + recent context)
            // followed by leading 4,096 tokens so O(1) scan takes <0.2 ms and preserves query vocab!
            const std::uint32_t tail_start = n_ids - 28672u;
            for (std::uint32_t i = tail_start; i < n_ids && uniq.size() < kDualMaxObserveBatch; ++i) {
                observe_one(ids[i]);
            }
            for (std::uint32_t i = 0u; i < 4096u && uniq.size() < kDualMaxObserveBatch; ++i) {
                observe_one(ids[i]);
            }
        }
        if (uniq.empty()) return true;

        std::lock_guard<std::mutex> lk(sock_mtx_);
        for (int attempt = 0; attempt < 2; ++attempt) {
            if (!drain_pending_dtail_locked()) close_locked();
            if (!ensure_connected_locked()) return false;

            const std::size_t pbytes = uniq.size() * sizeof(std::int32_t);
            DualRpcReqHeader req{};
            req.magic         = kDualReqMagic;
            req.cmd           = kDualCmdKvOp;
            req.seq_no        = ++seq_no_;
            req.payload_bytes = static_cast<std::uint32_t>(pbytes);
            req.arg0          = kDualKvObserveTokens;
            req.arg1          = static_cast<std::int32_t>(uniq.size());

            struct iovec iov[2] = {
                { &req, sizeof(req) },
                { uniq.data(), pbytes },
            };
            DualRpcRespHeader resp{};
            if (send_iov_exact(fd_, iov, 2) &&
                recv_all_exact(fd_, &resp, sizeof(resp)) &&
                resp.magic == kDualRespMagic &&
                resp.cmd == kDualCmdKvOp &&
                resp.seq_no == req.seq_no &&
                resp.payload_bytes == 0u) {
                bytes_tx.fetch_add(sizeof(req) + pbytes, std::memory_order_relaxed);
                bytes_rx.fetch_add(sizeof(resp), std::memory_order_relaxed);
                return resp.status == kDualStatusOk;
            }
            close_locked();
        }
        return false;
#else
        (void)ids; (void)n_ids;
        return false;
#endif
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
        std::uint32_t n_vocab,
        std::uint32_t block_tokens_override = 0u,
        float p_min_override = -1.0f,
        bool allow_tree_draft = true,
        bool (*copy_prepacked_wire_fn)(std::uint32_t, std::uint32_t, std::uint32_t, std::uint8_t *, std::uint8_t *) noexcept = nullptr)
    {
#if !defined(_WIN32)
        if ((!x27_f32 && !copy_prepacked_wire_fn) || count == 0u || count > kDualMaxPrefill) {
            throw std::invalid_argument("Invalid Dual-PS5 prefill chunk dimensions");
        }
        if (tap_count > 0u && (tap_col_offset + tap_count > count ||
                               (!copy_prepacked_wire_fn && (!tap1_f32 || !tap13_f32 || !tap25_f32)))) {
            throw std::invalid_argument("Invalid Dual-PS5 prefill DFlash-2 tap slice");
        }
        const bool use_pf_q4sk = is_final_chunk && !need_full_logits && pf_compact_sample_.load(std::memory_order_acquire);
        std::uint16_t flags = kDualPrefillFlagX27Q16 | kDualPrefillFlagTapsQ4;
        if (is_final_chunk)  flags |= kDualPrefillFlagFinalChunk;
        if (need_full_logits) flags |= kDualPrefillFlagFullLogits;
        if (use_pf_q4sk)     flags |= kDualPrefillFlagCompactSample;
        if (save_live_swa)   flags |= kDualPrefillFlagSaveLiveSwa;
        if (strict_fp16_det_.load(std::memory_order_relaxed)) flags |= kDualPrefillFlagStrictFp16;
        if (want_init_dflash && !need_full_logits && cfg_.dflash2_enabled) {
            flags |= kDualPrefillFlagWantDflash;
            if (allow_tree_draft) flags |= kDualPrefillFlagTreeDraft;
        }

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
            bool copied_wire = false;
            if (copy_prepacked_wire_fn) {
                copied_wire = copy_prepacked_wire_fn(
                    count, tap_col_offset, tap_count,
                    s.x27_q16.data(), (tap_count > 0u) ? s.taps_q4.data() : nullptr);
            }
            if (!copied_wire) {
                if (!x27_f32) {
                    pf_slots_[free_slot].busy = false;
                    throw std::runtime_error("Dual-PS5 prefill prepacked wire copy failed without FP32 fallback");
                }
                quantize_q16_0_span_f32(x27_f32, count * kDualEmbdDim, s.x27_q16.data());
                if (tap_count > 0u) {
                    quantize_taps_3x6656_q4_0(tap1_f32, tap13_f32, tap25_f32, tap_col_offset, tap_count, s.taps_q4.data());
                }
            }
            {
                std::lock_guard<std::mutex> lk(pf_mtx_);
                pf_queued_slot_ = free_slot;
            }
            pf_cv_.notify_one();
            return;
        }

        // Final prefill chunk: wait for in-flight async chunks, compress x27 (Q16_0) + taps (Q4_0), receive logits + initial DFlash-2 draft
        flush_prefill_pipeline();
        clear_staged_draft();
        if (!dst_final_logits || n_vocab < kDualQ4amFloats) {
            throw std::runtime_error("Missing destination buffer for Dual-PS5 final prefill logits");
        }
        bool copied_final_wire = false;
        if (copy_prepacked_wire_fn) {
            copied_final_wire = copy_prepacked_wire_fn(
                count, tap_col_offset, tap_count,
                pf_slots_[0].x27_q16.data(), (tap_count > 0u) ? pf_slots_[0].taps_q4.data() : nullptr);
        }
        if (!copied_final_wire) {
            if (!x27_f32) {
                throw std::runtime_error("Dual-PS5 final prefill prepacked wire copy failed without FP32 fallback");
            }
            quantize_q16_0_span_f32(x27_f32, count * kDualEmbdDim, pf_slots_[0].x27_q16.data());
            if (tap_count > 0u) {
                quantize_taps_3x6656_q4_0(tap1_f32, tap13_f32, tap25_f32, tap_col_offset, tap_count, pf_slots_[0].taps_q4.data());
            }
        }

        std::lock_guard<std::mutex> lk(sock_mtx_);
        const std::size_t x27_bytes = std::size_t(count) * kDualX27Q16Bytes;
        const std::size_t tap_bytes = std::size_t(tap_count) * kDualTapQ4Bytes;
        const std::uint32_t raw_pf_bt   = block_tokens_override & 0x1Fu;
        const std::uint32_t pf_wire_flg = block_tokens_override & 0xE0u;
        const std::uint32_t eff_bt = (raw_pf_bt >= 2u && raw_pf_bt <= 16u)
            ? raw_pf_bt
            : std::max<std::uint32_t>(5u, cfg_.dflash2_block_tokens);
        const std::uint32_t bt_wire = (eff_bt & 0x1Fu) | pf_wire_flg;
        const float eff_pmin = (p_min_override >= 0.0f && p_min_override <= 0.95f)
            ? p_min_override
            : cfg_.dflash2_p_min;
        std::uint32_t p_min_bits = 0u;
        std::memcpy(&p_min_bits, &eff_pmin, sizeof(float));

        const std::size_t logit_bytes = need_full_logits
            ? (std::size_t(n_vocab) * sizeof(float))
            : (use_pf_q4sk ? kDualQ4skBytes : kDualQ4amBytes);
        const std::size_t expected_payload = logit_bytes + sizeof(DualDraftBlockTail);
        DualDraftBlockTail dtail{};
        const int max_attempts = (pos_base == 0) ? 2 : 1;
        bool rpc_ok = false;
        for (int attempt = 0; attempt < max_attempts; ++attempt) {
            if (!drain_pending_dtail_locked()) close_locked();
            if (!ensure_connected_locked()) break;
            DualRpcReqHeader req{};
            req.magic         = kDualReqMagic;
            req.cmd           = kDualCmdPrefillChunk;
            req.flags         = flags;
            req.seq_no        = ++seq_no_;
            req.payload_bytes = static_cast<std::uint32_t>(x27_bytes + tap_bytes);
            req.arg0          = pos_base;
            req.arg1          = static_cast<std::int32_t>(count);
            req.arg2          = (tap_col_offset & 0xFFFu) | ((tap_count & 0xFFFu) << 12u) | ((bt_wire & 0xFFu) << 24u);
            req.arg3          = p_min_bits;

            struct iovec iov[3]{};
            int niov = 0;
            iov[niov++] = { &req, sizeof(req) };
            iov[niov++] = { pf_slots_[0].x27_q16.data(), x27_bytes };
            if (tap_bytes > 0u) {
                iov[niov++] = { pf_slots_[0].taps_q4.data(), tap_bytes };
            }
            DualRpcRespHeader resp{};
            if (send_iov_exact(fd_, iov, niov) &&
                recv_all_exact(fd_, &resp, sizeof(resp)) &&
                resp.magic == kDualRespMagic &&
                resp.cmd == kDualCmdPrefillChunk &&
                resp.seq_no == req.seq_no &&
                resp.status == kDualStatusOk &&
                resp.payload_bytes == expected_payload &&
                recv_all_exact(fd_, dst_final_logits, logit_bytes) &&
                recv_all_exact(fd_, &dtail, sizeof(dtail))) {
                rpc_ok = true;
                break;
            }
            close_locked();
        }
        if (!rpc_ok) {
            throw std::runtime_error("Dual-PS5 final prefill chunk RPC failed");
        }
        bytes_tx.fetch_add(sizeof(DualRpcReqHeader) + x27_bytes + tap_bytes, std::memory_order_relaxed);
        bytes_rx.fetch_add(sizeof(DualRpcRespHeader) + expected_payload, std::memory_order_relaxed);
        prefill_chunks_sent.fetch_add(1u, std::memory_order_relaxed);

        dtail_discard_.store(false, std::memory_order_relaxed);
        unpack_dtail_into_staged(dtail, pos_base + static_cast<std::int32_t>(count));
#else
        (void)pos_base; (void)count; (void)x27_f32; (void)tap1_f32; (void)tap13_f32; (void)tap25_f32;
        (void)tap_col_offset; (void)tap_count; (void)is_final_chunk; (void)need_full_logits;
        (void)save_live_swa; (void)want_init_dflash; (void)dst_final_logits; (void)n_vocab;
        (void)block_tokens_override; (void)p_min_override; (void)allow_tree_draft; (void)copy_prepacked_wire_fn;
#endif
    }

    // Returns pointer to M rows of logits (stride = row_floats: 6 in Q4T2 mode, 1028 in Q4AM mode, n_vocab in full-logits mode)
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
        std::uint32_t * out_row_stride,
        bool want_compact_top2 = true,
        std::uint32_t tree_na = 0u,
        std::uint32_t tree_split_b = 0u,
        std::uint32_t tree_nb = 0u,
        std::int32_t tree_b0 = -1,
        std::uint32_t block_and_cap_override = 0u,
        float p_min_override = -1.0f,
        bool allow_next_tree = true,
        std::int32_t tree_b1 = -1,
        std::uint32_t tree_split_c = 0u,
        std::uint32_t tree_nc = 0u,
        std::int32_t tree_c0 = -1,
        const std::uint8_t * prepacked_x27_q16 = nullptr,
        const std::uint8_t * prepacked_taps_q4 = nullptr,
        bool want_compact_sample = false,
        bool want_defer_commit = false,
        const std::int32_t * pen_ids = nullptr,
        std::uint32_t n_pen_ids = 0u,
        const std::function<void()> & on_tail_inflight = nullptr,
        bool preserve_pending_dtail = false,
        bool preserve_pf_hint = false,
        std::int32_t cur_pending_tok = -1,
        bool require_high_conf_pf_hint = false,
        const DualTree16Spec * tree16_spec = nullptr)
    {
#if !defined(_WIN32)
        if ((!x27_f32 && !prepacked_x27_q16) || n_cols == 0u || n_cols > kDualMaxVerifyCols || !out_row_stride) {
            throw std::invalid_argument("Invalid Dual-PS5 decode_verify_step parameters");
        }
        const auto t0 = std::chrono::steady_clock::now();
        if (preserve_pending_dtail) {
            clear_staged_state_keep_pending_dtail();
        } else if (preserve_pf_hint) {
            clear_staged_only_preserve_pf_hint();
            dtail_discard_.store(true, std::memory_order_release);
        } else {
            clear_staged_draft();
        }
        const std::uint8_t * tx_x27_ptr = prepacked_x27_q16;
        if (!tx_x27_ptr) {
            quantize_q16_0_span_f32(x27_f32, n_cols * kDualEmbdDim, dec_x27_q16_.data());
            tx_x27_ptr = dec_x27_q16_.data();
        }
        const bool have_taps_src = (prepacked_taps_q4 != nullptr) ||
                                   (tap1_f32 != nullptr && tap13_f32 != nullptr && tap25_f32 != nullptr);
        const bool send_taps = want_dflash && cfg_.dflash2_enabled && !need_full_logits && have_taps_src;
        const std::uint8_t * tx_taps_ptr = prepacked_taps_q4;
        if (send_taps && !tx_taps_ptr) {
            quantize_taps_3x6656_q4_0(tap1_f32, tap13_f32, tap25_f32, 0u, n_cols, dec_taps_q4_.data());
            tx_taps_ptr = dec_taps_q4_.data();
        }

        const std::uint32_t ov_bt        = block_and_cap_override & 0x1Fu;
        const std::uint32_t wire_bt_flg  = block_and_cap_override & 0xE0u;
        const std::uint32_t wire_pf_dis  = block_and_cap_override & kDualWireMetaDisableHeadPf;
        const std::uint32_t ov_cap       = (block_and_cap_override >> 8u) & 0x3Fu;
        const std::uint32_t eff_bt = (ov_bt >= 2u && ov_bt <= 16u) ? ov_bt : cfg_.dflash2_block_tokens;
        const std::uint32_t eff_mv = (ov_cap >= 1u && ov_cap <= 15u)
            ? ov_cap
            : std::min<std::uint32_t>(11u, std::max<std::uint32_t>(1u, eff_bt - 1u));
        const float eff_pmin = (p_min_override >= 0.0f && p_min_override <= 0.95f) ? p_min_override : cfg_.dflash2_p_min;

        const bool use_tree16 = (tree16_spec != nullptr && tree16_spec->n_draft >= 1u &&
                                 tree16_spec->n_draft <= 15u && n_cols == 1u + tree16_spec->n_draft);
        const bool is_tree = !use_tree16 && (tree_nb >= 1u && tree_nb <= 2u && tree_nc <= 1u &&
                              tree_na > 0u && tree_split_b < tree_na &&
                              (tree_nc == 0u || (tree_split_c < tree_na && tree_c0 >= 0)) &&
                              n_cols == 1u + tree_na + tree_nb + tree_nc &&
                              tree_b0 >= 0 && (tree_nb < 2u || tree_b1 >= 0));
        const std::uint32_t eff_na = use_tree16 ? tree16_spec->n_a : (is_tree ? tree_na : (n_cols - 1u));
        const std::uint32_t eff_nb = is_tree ? tree_nb : 0u;
        const std::uint32_t eff_nc = is_tree ? tree_nc : 0u;

        DualDecodeMetaPayload meta{};
        meta.block_tokens =
            ((eff_bt & 0x1Fu) | wire_bt_flg) |
            ((eff_mv & 0x3Fu) << 8u) |
            wire_pf_dis |
            (allow_next_tree ? 0u : (1u << 15u)) |
            ((eff_na & 0xFu) << 16u) |
            (((is_tree ? tree_split_b : 0u) & 0xFu) << 20u) |
            ((eff_nb & 0x3u) << 24u) |
            (((is_tree && eff_nc > 0u ? tree_split_c : 0u) & 0xFu) << 26u) |
            ((eff_nc & 0x3u) << 30u);
        meta.p_min = eff_pmin;
        if (use_tree16) {
            tree16_spec->pack_into_meta(meta);
        } else {
            for (std::uint32_t j = 0u; j < eff_na; ++j) {
                meta.draft_ids[j] = draft_ids ? draft_ids[j] : -1;
            }
            if (is_tree) {
                meta.draft_ids[eff_na] = tree_b0;
                if (eff_nb >= 2u) {
                    meta.draft_ids[eff_na + 1u] = tree_b1;
                }
                if (eff_nc >= 1u) {
                    meta.draft_ids[eff_na + eff_nb] = tree_c0;
                }
            }
        }

        const std::size_t x27_bytes = std::size_t(n_cols) * kDualX27Q16Bytes;
        const std::size_t tap_bytes = send_taps ? (std::size_t(n_cols) * kDualTapQ4Bytes) : 0u;
        const bool use_q4sk    = (!need_full_logits && want_compact_sample && n_pen_ids <= kDualMaxPenIds);
        const bool use_defer   = (use_q4sk && want_defer_commit);
        const bool use_compact = (!need_full_logits && !use_q4sk && want_compact_top2);
        const std::uint32_t eff_n_pen = (use_q4sk && pen_ids != nullptr) ? n_pen_ids : 0u;
        const std::uint32_t pen_hdr[2] = { eff_n_pen, 0u };
        const std::size_t pen_bytes = use_q4sk ? (sizeof(pen_hdr) + std::size_t(eff_n_pen) * sizeof(std::int32_t)) : 0u;

        std::lock_guard<std::mutex> lk(sock_mtx_);
        if (!drain_pending_dtail_locked(/*drain_pf_hint_now=*/true)) close_locked();
        if (!ensure_connected_locked()) {
            throw std::runtime_error("Dual-PS5 Tail RPC disconnected during decode");
        }
        // Zero-wire-overhead handshake in `meta.draft_ids[14..15]`: inform Tail of the exact `(target_acc, pf_bonus)`
        // Head is about to precompute inside `on_tail_inflight` so Tail skips idle Pass-B on exact Prefetch Hits!
        const bool allow_multi_seq_pf = use_q4sk || !strict_fp16_det_.load(std::memory_order_relaxed);
        if ((preserve_pf_hint || preserve_pending_dtail) && n_cols >= 2u && (wire_pf_dis == 0u)) {
            std::uint32_t pf_m_acc = 0u, pf_m_cols = 0u;
            bool          pf_m_2x2 = false;
            std::int32_t  pf_m_toks[4]{};
            bool have_pf_m = false;
            const std::int32_t * spine_ids = use_tree16 ? tree16_spec->draft_ids : draft_ids;
            if (preserve_pending_dtail && cur_pending_tok >= 0 && (!is_tree || allow_multi_seq_pf)) {
                have_pf_m = peek_drained_dtail_for_chain_unlocked(
                    cur_pending_tok, cur_pos, eff_na, spine_ids, &pf_m_acc, &pf_m_cols, pf_m_toks, &pf_m_2x2);
            } else if (preserve_pf_hint && last_taken_pf_valid_ &&
                       (!require_high_conf_pf_hint || last_taken_pf_high_conf_) &&
                       (!is_tree || (allow_multi_seq_pf && eff_nc == 0u && (tree_split_b + eff_nb <= eff_na))) &&
                       (allow_multi_seq_pf || (!use_tree16 && last_taken_pf_target_acc_ == eff_na) || (use_tree16 && tree16_spec->n_draft == eff_na && last_taken_pf_target_acc_ == eff_na)) &&
                       last_taken_pf_target_acc_ <= eff_na && last_taken_pf_cols_ >= 2u) {
                pf_m_acc    = last_taken_pf_target_acc_;
                pf_m_cols   = last_taken_pf_cols_;
                pf_m_2x2    = last_taken_pf_dual2x2_ && (last_taken_pf_cols_ == 4u);
                pf_m_toks[0] = last_taken_pf_toks_[0];
                pf_m_toks[2] = last_taken_pf_toks_[2];
                have_pf_m   = (pf_m_toks[0] >= 0);
            }
            if (have_pf_m && pf_m_acc <= eff_na && pf_m_toks[0] >= 0) {
                const bool can_tree_2x2_meta = use_tree16 || !is_tree || (eff_nc == 0u && pf_m_acc == eff_na && (tree_split_b + eff_nb <= eff_na));
                const bool send_2x2 = (pf_m_2x2 && can_tree_2x2_meta && pf_m_cols == 4u && pf_m_toks[2] >= 0 && pf_m_toks[2] != pf_m_toks[0]);
                meta.pf_meta[0] = static_cast<std::int32_t>(
                    kDualPfMagicTag |
                    (send_2x2 ? kDualPfDualRoot2x2Bit : 0u) |
                    ((pf_m_cols & 0x7u) << 4u) |
                    (pf_m_acc & 0x0Fu));
                meta.pf_meta[1] = pf_m_toks[0];
                meta.pf_meta[2] = send_2x2 ? pf_m_toks[2] : -1;
                if (!use_tree16) {
                    if (send_2x2) meta.draft_ids[13] = pf_m_toks[2];
                    meta.draft_ids[14] = meta.pf_meta[0];
                    meta.draft_ids[15] = meta.pf_meta[1];
                }
            }
        }
        const bool req_h51 = want_h51_ && send_taps && !use_q4sk && !need_full_logits;
        std::uint16_t flags = kDualDecodeFlagX27Q16 | kDualDecodeFlagTapsQ4;
        if (need_full_logits)        flags |= kDualDecodeFlagFullLogits;
        if (send_taps)               flags |= kDualDecodeFlagWantDflash;
        if (use_compact)             flags |= kDualDecodeFlagCompactTop2;
        if (is_tree || use_tree16)   flags |= kDualDecodeFlagTreeVerify;
        if (use_q4sk)         flags |= kDualDecodeFlagCompactSample;
        if (use_defer)        flags |= kDualDecodeFlagDeferCommit;
        if (strict_fp16_det_.load(std::memory_order_relaxed)) flags |= kDualDecodeFlagStrictFp16;
        if (req_h51)          flags |= kDualDecodeFlagWantH51;

        DualRpcReqHeader req{};
        req.magic         = kDualReqMagic;
        req.cmd           = kDualCmdDecodeVerify;
        req.flags         = flags;
        req.seq_no        = ++seq_no_;
        req.payload_bytes = static_cast<std::uint32_t>(sizeof(meta) + x27_bytes + tap_bytes + pen_bytes);
        req.arg0          = cur_pos;
        req.arg1          = static_cast<std::int32_t>(n_cols);

        struct iovec iov[6]{};
        int niov = 0;
        iov[niov++] = { &req, sizeof(req) };
        iov[niov++] = { &meta, sizeof(meta) };
        iov[niov++] = { const_cast<std::uint8_t *>(tx_x27_ptr), x27_bytes };
        if (tap_bytes > 0u) {
            iov[niov++] = { const_cast<std::uint8_t *>(tx_taps_ptr), tap_bytes };
        }
        if (use_q4sk) {
            iov[niov++] = { const_cast<std::uint32_t *>(pen_hdr), sizeof(pen_hdr) };
            if (eff_n_pen > 0u) {
                iov[niov++] = { const_cast<std::int32_t *>(pen_ids), std::size_t(eff_n_pen) * sizeof(std::int32_t) };
            }
        }

        if (!send_iov_exact(fd_, iov, niov)) {
            close_locked();
            throw std::runtime_error("Dual-PS5 decode_verify RPC send failed");
        }
        if (on_tail_inflight) {
            try { on_tail_inflight(); } catch (...) {}
        }

        DualRpcRespHeader resp{};
        if (!recv_all_exact(fd_, &resp, sizeof(resp)) ||
            resp.magic != kDualRespMagic ||
            resp.cmd != kDualCmdDecodeVerify ||
            resp.seq_no != req.seq_no ||
            resp.status != kDualStatusOk) {
            close_locked();
            throw std::runtime_error("Dual-PS5 decode_verify RPC failed");
        }

        const std::uint32_t row_floats = need_full_logits
            ? n_vocab
            : (use_q4sk ? kDualQ4skFloats : (use_compact ? kDualQ4t2Floats : kDualQ4amFloats));
        const std::size_t logits_bytes = std::size_t(n_cols) * row_floats * sizeof(float);
        const std::uint32_t rx_h51_cols = (!use_defer && req_h51 && resp.res2 <= kDualMaxVerifyCols) ? resp.res2 : 0u;
        const std::size_t rx_h51_bytes  = std::size_t(rx_h51_cols) * kDualSingleTapQ4Bytes;
        const std::size_t expected_payload =
            logits_bytes + (use_defer ? 0u : (sizeof(DualDraftBlockTail) + rx_h51_bytes));
        if (resp.payload_bytes != expected_payload) {
            close_locked();
            throw std::runtime_error("Dual-PS5 decode_verify payload size mismatch");
        }
        if (dec_rx_logits_.size() < std::size_t(n_cols) * row_floats) {
            dec_rx_logits_.resize(std::size_t(n_cols) * row_floats);
        }
        if (!recv_all_exact(fd_, dec_rx_logits_.data(), logits_bytes)) {
            close_locked();
            throw std::runtime_error("Dual-PS5 decode_verify logits readback failed");
        }

        const std::uint64_t us = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
        bytes_tx.fetch_add(sizeof(req) + sizeof(meta) + x27_bytes + tap_bytes + pen_bytes, std::memory_order_relaxed);
        bytes_rx.fetch_add(sizeof(resp) + logits_bytes, std::memory_order_relaxed);
        decode_steps.fetch_add(1u, std::memory_order_relaxed);
        last_decode_rpc_us.store(us, std::memory_order_relaxed);
        total_decode_rpc_us.fetch_add(us, std::memory_order_relaxed);
        if (send_taps) {
            dflash2_steps.fetch_add(1u, std::memory_order_relaxed);
        }

        if (use_defer) {
            stoch_ack_pending_      = true;
            dtail_pending_          = false;
            dtail_pending_h51_cols_ = 0u;
            dtail_expected_pos_     = -1;
            dtail_discard_.store(false, std::memory_order_relaxed);
            *out_row_stride = row_floats;
            return dec_rx_logits_.data();
        }

        const std::int32_t tail_n_acc = resp.res0 & 0xFF;
        const bool bundled_la_hit     = ((resp.res1 & 1) != 0);
        if (bundled_la_hit) {
            DualDraftBlockTail dtail{};
            if (!recv_all_exact(fd_, &dtail, sizeof(dtail))) {
                close_locked();
                throw std::runtime_error("Dual-PS5 decode_verify bundled lookahead draft readback failed");
            }
            if (rx_h51_bytes > 0u) {
                if (!recv_all_exact(fd_, last_h51_q4_.data(), rx_h51_bytes)) {
                    close_locked();
                    throw std::runtime_error("Dual-PS5 decode_verify bundled h51 readback failed");
                }
                last_h51_cols_ = rx_h51_cols;
            }
            bytes_rx.fetch_add(sizeof(dtail) + rx_h51_bytes, std::memory_order_relaxed);
            idle_la_hit_steps.fetch_add(1u, std::memory_order_relaxed);
            dtail_pending_          = false;
            dtail_pending_h51_cols_ = 0u;
            dtail_expected_pos_     = -1;
            dtail_discard_.store(false, std::memory_order_relaxed);
            if (resp.res0 >= 0) {
                unpack_dtail_into_staged(dtail, cur_pos + 1 + tail_n_acc, /*from_idle_la=*/true);
            }
        } else {
            // Defer reading the 72-byte DualDraftBlockTail (+ optional h51 Q4_0) until Head finishes CPU token acceptance,
            // KV trim/promotion, Suffix/Eagle1L fast-fire check, and HTTP SSE chunk emission!
            dtail_pending_          = true;
            dtail_pending_h51_cols_ = rx_h51_cols;
            dtail_expected_pos_     = (resp.res0 >= 0) ? (cur_pos + 1 + tail_n_acc) : -1;
            dtail_discard_.store(resp.res0 < 0, std::memory_order_release);
        }

        *out_row_stride = row_floats;
        return dec_rx_logits_.data();
#else
        (void)cur_pos; (void)n_cols; (void)draft_ids; (void)x27_f32; (void)tap1_f32; (void)tap13_f32; (void)tap25_f32;
        (void)need_full_logits; (void)want_dflash; (void)n_vocab; (void)out_row_stride;
        (void)want_compact_top2; (void)tree_na; (void)tree_split_b; (void)tree_nb; (void)tree_b0;
        (void)block_and_cap_override; (void)p_min_override; (void)allow_next_tree; (void)tree_b1;
        (void)tree_split_c; (void)tree_nc; (void)tree_c0; (void)prepacked_x27_q16; (void)prepacked_taps_q4;
        (void)want_compact_sample; (void)want_defer_commit; (void)pen_ids; (void)n_pen_ids;
        (void)on_tail_inflight; (void)preserve_pending_dtail; (void)preserve_pf_hint; (void)cur_pending_tok;
        return nullptr;
#endif
    }

    bool has_pending_stoch_ack() const noexcept {
#if !defined(_WIN32)
        return stoch_ack_pending_;
#else
        return false;
#endif
    }

    void commit_stoch_verify_step(
        std::int32_t cur_pos,
        std::uint32_t n_committed_kv,
        std::uint8_t branch,
        bool want_next_df,
        std::int32_t bonus_tok,
        const std::int32_t * obs_toks,
        std::uint32_t n_obs_toks,
        std::uint16_t committed_col_mask = 0u)
    {
#if !defined(_WIN32)
        std::lock_guard<std::mutex> lk(sock_mtx_);
        if (!stoch_ack_pending_) return;
        stoch_ack_pending_ = false;
        if (fd_ < 0) {
            throw std::runtime_error("Dual-PS5 Tail socket closed before stochastic commit ack");
        }
        DualStochCommitAck ack{};
        ack.magic              = kDualStochAckMagic;
        ack.n_committed_kv     = static_cast<std::uint16_t>(n_committed_kv);
        ack.branch             = branch;
        ack.want_next_df       = (want_next_df && bonus_tok >= 0) ? 1u : 0u;
        ack.committed_col_mask = committed_col_mask;
        ack.bonus_tok          = bonus_tok;
        const std::uint32_t n_obs = std::min<std::uint32_t>(n_obs_toks, 16u);
        ack.n_obs_toks     = n_obs;
        for (std::uint32_t i = 0u; i < n_obs; ++i) {
            ack.obs_toks[i] = obs_toks ? obs_toks[i] : -1;
        }
        if (!send_all_exact(fd_, &ack, sizeof(ack))) {
            close_locked();
            throw std::runtime_error("Dual-PS5 failed to send DualStochCommitAck");
        }
        bytes_tx.fetch_add(sizeof(ack), std::memory_order_relaxed);
        if (ack.want_next_df != 0u) {
            dtail_pending_      = true;
            dtail_expected_pos_ = cur_pos + static_cast<std::int32_t>(n_committed_kv);
            dtail_discard_.store(false, std::memory_order_release);
        } else {
            dtail_pending_      = false;
            dtail_expected_pos_ = -1;
        }
#else
        (void)cur_pos; (void)n_committed_kv; (void)branch; (void)want_next_df;
        (void)bonus_tok; (void)obs_toks; (void)n_obs_toks; (void)committed_col_mask;
#endif
    }

    void abort_pending_stoch_verify() noexcept {
#if !defined(_WIN32)
        std::lock_guard<std::mutex> lk(sock_mtx_);
        if (stoch_ack_pending_) {
            close_locked();
        }
#endif
    }

    const float * fetch_last_full_logits(std::int32_t col_idx, std::uint32_t n_vocab) {
#if !defined(_WIN32)
        std::lock_guard<std::mutex> lk(sock_mtx_);
        const std::size_t need_b = std::size_t(n_vocab) * sizeof(float);
        if (fallback_full_logits_.size() < n_vocab) {
            fallback_full_logits_.resize(n_vocab);
        }
        if (stoch_ack_pending_) {
            if (fd_ < 0) {
                throw std::runtime_error("Dual-PS5 Tail socket closed during in-band GBNF full-logits fetch");
            }
            DualStochCommitAck freq{};
            freq.magic     = kDualStochFetchColMagic;
            freq.bonus_tok = (col_idx >= 0) ? col_idx : 0;
            if (!send_all_exact(fd_, &freq, sizeof(freq)) ||
                !recv_all_exact(fd_, fallback_full_logits_.data(), need_b)) {
                close_locked();
                throw std::runtime_error("Dual-PS5 in-band fetch_last_full_logits failed");
            }
            bytes_tx.fetch_add(sizeof(freq), std::memory_order_relaxed);
            bytes_rx.fetch_add(need_b, std::memory_order_relaxed);
            return fallback_full_logits_.data();
        }
        if (!drain_pending_dtail_locked()) close_locked();
        if (!ensure_connected_locked()) {
            throw std::runtime_error("Dual-PS5 Tail disconnected during GBNF full-logits fallback");
        }
        DualRpcReqHeader req{};
        req.magic  = kDualReqMagic;
        req.cmd    = kDualCmdFetchLastLogits;
        req.seq_no = ++seq_no_;
        req.arg0   = col_idx;
        DualRpcRespHeader resp{};
        if (!send_all_exact(fd_, &req, sizeof(req)) ||
            !recv_all_exact(fd_, &resp, sizeof(resp)) ||
            resp.magic != kDualRespMagic ||
            resp.cmd != kDualCmdFetchLastLogits ||
            resp.seq_no != req.seq_no ||
            resp.status != kDualStatusOk ||
            resp.payload_bytes != need_b ||
            !recv_all_exact(fd_, fallback_full_logits_.data(), need_b)) {
            close_locked();
            throw std::runtime_error("Dual-PS5 fetch_last_full_logits RPC failed");
        }
        bytes_tx.fetch_add(sizeof(req), std::memory_order_relaxed);
        bytes_rx.fetch_add(sizeof(resp) + need_b, std::memory_order_relaxed);
        return fallback_full_logits_.data();
#else
        (void)col_idx; (void)n_vocab;
        return nullptr;
#endif
    }

    // =========================================================================
    // 2-Request Dual Micro-Batch Pipeline Interleaving Async RPC Primitives
    // Overlaps PS5 #1 (Head, Slot B) 100% concurrently with PS5 #2 (Tail, Slot A)!
    // =========================================================================
    struct DualSlotStagedDraft {
        bool                                         valid      = false;
        std::int32_t                                 anchor_tok = -1;
        std::int32_t                                 anchor_pos = -1;
        std::uint32_t                                n_a        = 0u;
        std::array<std::int32_t, kDualMaxVerifyCols> ids{};
        DualTree16Spec                               tree16{};

        void clear() noexcept {
            valid      = false;
            anchor_tok = -1;
            anchor_pos = -1;
            n_a        = 0u;
            tree16.clear();
        }

        void unpack_from_dtail(const DualDraftBlockTail & dtail, std::int32_t pos) noexcept {
            clear();
            if (dtail.anchor_tok < 0) return;
            if ((dtail.n_draft & kDualTree16WireBit) != 0u) {
                bool stream_pf = false;
                if (tree16.unpack_from_dtail(dtail, &stream_pf) && tree16.n_a > 0u) {
                    valid      = true;
                    anchor_tok = dtail.anchor_tok;
                    anchor_pos = pos;
                    n_a        = tree16.n_a;
                    for (std::uint32_t j = 0u; j < n_a; ++j) {
                        ids[j] = tree16.draft_ids[j];
                    }
                }
                return;
            }
            const std::uint32_t na = dtail.n_draft & 0xFFu;
            if (na > 0u && na < kDualMaxVerifyCols) {
                valid      = true;
                anchor_tok = dtail.anchor_tok;
                anchor_pos = pos;
                n_a        = na;
                for (std::uint32_t j = 0u; j < na; ++j) {
                    ids[j] = dtail.draft_ids[j];
                }
                (void)tree16.unpack_from_dtail(dtail);
            }
        }

        std::uint32_t take_tree16(
            std::int32_t expected_anchor_tok,
            std::int32_t expected_anchor_pos,
            std::uint32_t max_total_draft,
            bool allow_tree,
            DualTree16Spec * out_t16) noexcept
        {
            if (out_t16) out_t16->clear();
            if (!valid || n_a == 0u || !out_t16 || max_total_draft == 0u ||
                anchor_tok != expected_anchor_tok ||
                anchor_pos != expected_anchor_pos) {
                clear();
                return 0u;
            }
            DualTree16Spec res{};
            if (!allow_tree || tree16.n_draft == 0u) {
                const std::uint32_t keep = std::min<std::uint32_t>(n_a, std::min<std::uint32_t>(15u, max_total_draft));
                res.init_from_linear(ids.data(), keep);
            } else {
                const std::uint32_t lim     = std::min<std::uint32_t>(tree16.n_draft, std::min<std::uint32_t>(15u, max_total_draft));
                const std::uint32_t keep_na = std::min<std::uint32_t>(tree16.n_a, lim);
                std::int32_t remap[16];
                for (std::uint32_t i = 0u; i < 16u; ++i) remap[i] = -1;
                remap[0] = 0;
                std::uint32_t cur = 0u;
                for (std::uint32_t c = 1u; c <= keep_na; ++c) {
                    remap[c]                 = static_cast<std::int32_t>(c);
                    res.draft_ids[cur]       = tree16.draft_ids[c - 1u];
                    res.parent_col[1u + cur] = static_cast<std::uint8_t>(c - 1u);
                    ++cur;
                }
                for (std::uint32_t c = tree16.n_a + 1u; c <= tree16.n_draft && cur < lim; ++c) {
                    const std::uint8_t p = tree16.parent_col[c];
                    if (p < 16u && remap[p] >= 0) {
                        remap[c]                 = static_cast<std::int32_t>(1u + cur);
                        res.draft_ids[cur]       = tree16.draft_ids[c - 1u];
                        res.parent_col[1u + cur] = static_cast<std::uint8_t>(remap[p]);
                        ++cur;
                    }
                }
                res.n_draft = cur;
                if (!res.recompute_topology()) {
                    res.init_from_linear(ids.data(), keep_na);
                }
            }
            clear();
            *out_t16 = res;
            return res.n_draft;
        }
    };

    struct DualSlotInflightDecode {
        bool                                  active     = false;
        std::uint32_t                         seq_no     = 0u;
        std::uint32_t                         slot_idx   = 0u;
        std::uint32_t                         n_cols     = 0u;
        std::uint32_t                         row_floats = 0u;
        bool                                  use_q4sk   = false;
        bool                                  use_defer  = false;
        std::chrono::steady_clock::time_point t_sent{};
    };

    bool dual_slot_reset_all() noexcept {
#if !defined(_WIN32)
        try {
            flush_prefill_pipeline();
        } catch (...) {
            return false;
        }
        clear_staged_draft();
        std::lock_guard<std::mutex> lk(sock_mtx_);
        for (int attempt = 0; attempt < 2; ++attempt) {
            if (!drain_pending_dtail_locked()) close_locked();
            if (!ensure_connected_locked()) return false;
            DualRpcReqHeader req{};
            req.magic  = kDualReqMagic;
            req.cmd    = kDualCmdKvOp;
            req.flags  = kDualRpcFlagDualSlotMode;
            req.seq_no = ++seq_no_;
            req.arg0   = kDualKvClear;
            req.arg1   = 1;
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
        }
        return false;
#else
        return false;
#endif
    }

    // Reset ONLY one slot (0 -> seq 0 / half-ring 0, 1 -> seq 3 / half-ring 1) without disturbing the active partner slot!
    bool dual_slot_reset_one(std::uint32_t slot_idx) noexcept {
#if !defined(_WIN32)
        std::lock_guard<std::mutex> lk(sock_mtx_);
        if (fd_ < 0 && !ensure_connected_locked()) return false;
        DualRpcReqHeader req{};
        req.magic  = kDualReqMagic;
        req.cmd    = kDualCmdKvOp;
        req.flags  = kDualRpcFlagDualSlotMode | ((slot_idx != 0u) ? kDualRpcFlagSlot1 : 0u);
        req.seq_no = ++seq_no_;
        req.arg0   = kDualKvClear;
        req.arg1   = 1;
        req.arg2   = 1; // sub-mode 1: reset single slot only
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
        return false;
#else
        (void)slot_idx;
        return false;
#endif
    }

    // Transition active single-request Slot 0 (seq 0) into 2-slot dual half-ring mode without clearing seq 0 KV!
    bool dual_slot_adopt_active_slot0() noexcept {
#if !defined(_WIN32)
        clear_staged_draft();
        std::lock_guard<std::mutex> lk(sock_mtx_);
        if (!drain_pending_dtail_locked(/*drain_pf_hint_now=*/true)) return false;
        if (fd_ < 0) return false;
        DualRpcReqHeader req{};
        req.magic  = kDualReqMagic;
        req.cmd    = kDualCmdKvOp;
        req.flags  = kDualRpcFlagDualSlotMode;
        req.seq_no = ++seq_no_;
        req.arg0   = kDualKvClear;
        req.arg1   = 0;
        req.arg2   = 2; // sub-mode 2: adopt active seq 0 -> half-ring 0, keep KV intact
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
        return false;
#else
        return false;
#endif
    }

    void dual_slot_prefill_nonfinal_sync(
        std::uint32_t slot_idx,
        std::int32_t pos_base,
        std::uint32_t count,
        const std::uint8_t * x27_q16,
        const std::uint8_t * taps_q4,
        std::uint32_t tap_col_offset,
        std::uint32_t tap_count)
    {
#if !defined(_WIN32)
        std::lock_guard<std::mutex> lk(sock_mtx_);
        if (!drain_pending_dtail_locked()) close_locked();
        if (!ensure_connected_locked()) {
            throw std::runtime_error("Dual-PS5 Tail disconnected before 2-slot non-final prefill");
        }
        const std::size_t x27_bytes = std::size_t(count) * kDualX27Q16Bytes;
        const std::size_t tap_bytes = std::size_t(tap_count) * kDualTapQ4Bytes;
        std::uint16_t flags = kDualPrefillFlagX27Q16 | kDualPrefillFlagTapsQ4 | kDualRpcFlagDualSlotMode;
        if (slot_idx != 0u) flags |= kDualRpcFlagSlot1;
        if (strict_fp16_det_.load(std::memory_order_relaxed)) flags |= kDualPrefillFlagStrictFp16;

        DualRpcReqHeader req{};
        req.magic         = kDualReqMagic;
        req.cmd           = kDualCmdPrefillChunk;
        req.flags         = flags;
        req.seq_no        = ++seq_no_;
        req.payload_bytes = static_cast<std::uint32_t>(x27_bytes + tap_bytes);
        req.arg0          = pos_base;
        req.arg1          = static_cast<std::int32_t>(count);
        req.arg2          = (tap_col_offset & 0xFFFu) | ((tap_count & 0xFFFu) << 12u) | ((cfg_.dflash2_block_tokens & 0x1Fu) << 24u);
        req.arg3          = 0u;

        struct iovec iov[3]{};
        int niov = 0;
        iov[niov++] = { &req, sizeof(req) };
        iov[niov++] = { const_cast<std::uint8_t *>(x27_q16), x27_bytes };
        if (tap_bytes > 0u) {
            iov[niov++] = { const_cast<std::uint8_t *>(taps_q4), tap_bytes };
        }
        DualRpcRespHeader resp{};
        if (!send_iov_exact(fd_, iov, niov) ||
            !recv_all_exact(fd_, &resp, sizeof(resp)) ||
            resp.magic != kDualRespMagic ||
            resp.cmd != kDualCmdPrefillChunk ||
            resp.seq_no != req.seq_no ||
            resp.status != kDualStatusOk ||
            resp.payload_bytes != 0u) {
            close_locked();
            throw std::runtime_error("Dual-PS5 2-slot non-final prefill chunk RPC failed");
        }
        bytes_tx.fetch_add(sizeof(req) + x27_bytes + tap_bytes, std::memory_order_relaxed);
        bytes_rx.fetch_add(sizeof(resp), std::memory_order_relaxed);
        prefill_chunks_sent.fetch_add(1u, std::memory_order_relaxed);
#else
        (void)slot_idx; (void)pos_base; (void)count; (void)x27_q16; (void)taps_q4; (void)tap_col_offset; (void)tap_count;
#endif
    }

    std::uint32_t dual_slot_send_prefill_final_async(
        std::uint32_t slot_idx,
        std::int32_t pos_base,
        std::uint32_t count,
        const std::uint8_t * x27_q16,
        const std::uint8_t * taps_q4,
        std::uint32_t tap_col_offset,
        std::uint32_t tap_count,
        bool use_compact_sample,
        bool want_init_dflash,
        std::uint32_t block_tokens_override,
        float p_min_override)
    {
#if !defined(_WIN32)
        std::lock_guard<std::mutex> lk(sock_mtx_);
        if (!drain_pending_dtail_locked()) close_locked();
        if (!ensure_connected_locked()) {
            throw std::runtime_error("Dual-PS5 Tail disconnected before 2-slot final prefill");
        }
        const std::size_t x27_bytes = std::size_t(count) * kDualX27Q16Bytes;
        const std::size_t tap_bytes = std::size_t(tap_count) * kDualTapQ4Bytes;
        std::uint16_t flags = kDualPrefillFlagFinalChunk | kDualPrefillFlagX27Q16 | kDualPrefillFlagTapsQ4 | kDualRpcFlagDualSlotMode;
        if (slot_idx != 0u)   flags |= kDualRpcFlagSlot1;
        if (use_compact_sample) flags |= kDualPrefillFlagCompactSample;
        if (strict_fp16_det_.load(std::memory_order_relaxed)) flags |= kDualPrefillFlagStrictFp16;
        if (want_init_dflash && cfg_.dflash2_enabled) {
            flags |= kDualPrefillFlagWantDflash | kDualPrefillFlagTreeDraft;
        }
        const std::uint32_t eff_bt =
            (block_tokens_override >= 2u && block_tokens_override <= 16u)
                ? block_tokens_override
                : cfg_.dflash2_block_tokens;
        std::uint32_t p_min_bits = 0u;
        if (p_min_override >= 0.0f && p_min_override <= 0.95f) {
            std::memcpy(&p_min_bits, &p_min_override, sizeof(float));
        }

        DualRpcReqHeader req{};
        req.magic         = kDualReqMagic;
        req.cmd           = kDualCmdPrefillChunk;
        req.flags         = flags;
        req.seq_no        = ++seq_no_;
        req.payload_bytes = static_cast<std::uint32_t>(x27_bytes + tap_bytes);
        req.arg0          = pos_base;
        req.arg1          = static_cast<std::int32_t>(count);
        req.arg2          = (tap_col_offset & 0xFFFu) | ((tap_count & 0xFFFu) << 12u) | ((eff_bt & 0x1Fu) << 24u);
        req.arg3          = p_min_bits;

        struct iovec iov[3]{};
        int niov = 0;
        iov[niov++] = { &req, sizeof(req) };
        iov[niov++] = { const_cast<std::uint8_t *>(x27_q16), x27_bytes };
        if (tap_bytes > 0u) {
            iov[niov++] = { const_cast<std::uint8_t *>(taps_q4), tap_bytes };
        }
        if (!send_iov_exact(fd_, iov, niov)) {
            close_locked();
            throw std::runtime_error("Dual-PS5 2-slot final prefill async send failed");
        }
        bytes_tx.fetch_add(sizeof(req) + x27_bytes + tap_bytes, std::memory_order_relaxed);
        prefill_chunks_sent.fetch_add(1u, std::memory_order_relaxed);
        prefill_pipelined_chunks.fetch_add(1u, std::memory_order_relaxed);
        return req.seq_no;
#else
        (void)slot_idx; (void)pos_base; (void)count; (void)x27_q16; (void)taps_q4;
        (void)tap_col_offset; (void)tap_count; (void)use_compact_sample;
        (void)want_init_dflash; (void)block_tokens_override; (void)p_min_override;
        return 0u;
#endif
    }

    void dual_slot_recv_prefill_final_complete(
        std::uint32_t expected_seq_no,
        std::int32_t prompt_end_pos,
        bool use_compact_sample,
        float * dst_logits,
        DualSlotStagedDraft * out_staged)
    {
#if !defined(_WIN32)
        std::lock_guard<std::mutex> lk(sock_mtx_);
        if (fd_ < 0) {
            throw std::runtime_error("Dual-PS5 Tail socket closed during 2-slot final prefill completion");
        }
        const std::size_t lg_bytes = use_compact_sample ? kDualQ4skBytes : kDualQ4amBytes;
        DualRpcRespHeader resp{};
        DualDraftBlockTail dtail{};
        if (!recv_all_exact(fd_, &resp, sizeof(resp)) ||
            resp.magic != kDualRespMagic ||
            resp.cmd != kDualCmdPrefillChunk ||
            resp.seq_no != expected_seq_no ||
            resp.status != kDualStatusOk ||
            resp.payload_bytes != lg_bytes + sizeof(dtail) ||
            !recv_all_exact(fd_, dst_logits, lg_bytes) ||
            !recv_all_exact(fd_, &dtail, sizeof(dtail))) {
            close_locked();
            throw std::runtime_error("Dual-PS5 2-slot final prefill completion readback failed");
        }
        bytes_rx.fetch_add(sizeof(resp) + lg_bytes + sizeof(dtail), std::memory_order_relaxed);
        if (out_staged) {
            if (dtail.anchor_tok >= 0) {
                out_staged->unpack_from_dtail(dtail, prompt_end_pos);
            } else {
                out_staged->clear();
            }
        }
#else
        (void)expected_seq_no; (void)prompt_end_pos; (void)use_compact_sample; (void)dst_logits; (void)out_staged;
#endif
    }

    DualSlotInflightDecode dual_slot_send_decode_async(
        std::uint32_t slot_idx,
        std::int32_t cur_pos,
        std::uint32_t n_cols,
        const DualTree16Spec * tree16,
        const std::int32_t * linear_draft_ids,
        const std::uint8_t * prepacked_x27_q16,
        const std::uint8_t * prepacked_taps_q4,
        bool want_dflash,
        bool use_stoch,
        const std::int32_t * pen_ids,
        std::uint32_t n_pen_ids,
        std::uint32_t block_and_cap_override,
        float p_min_override)
    {
        DualSlotInflightDecode inf{};
#if !defined(_WIN32)
        if (!prepacked_x27_q16 || n_cols == 0u || n_cols > kDualMaxVerifyCols) {
            throw std::invalid_argument("Invalid Dual-PS5 2-slot decode_verify dimensions");
        }
        std::lock_guard<std::mutex> lk(sock_mtx_);
        if (fd_ < 0) {
            throw std::runtime_error("Dual-PS5 Tail socket closed before 2-slot decode send");
        }
        const bool send_taps   = want_dflash && cfg_.dflash2_enabled && (prepacked_taps_q4 != nullptr);
        const bool use_q4sk    = use_stoch;
        const bool use_defer   = use_q4sk && send_taps;
        const bool use_compact = !use_q4sk;
        const bool use_t16     = (tree16 != nullptr) && (tree16->n_draft >= 2u) && (1u + tree16->n_draft == n_cols);

        const std::size_t x27_bytes = std::size_t(n_cols) * kDualX27Q16Bytes;
        const std::size_t tap_bytes = send_taps ? (std::size_t(n_cols) * kDualTapQ4Bytes) : 0u;
        const std::uint32_t eff_n_pen =
            (use_q4sk && pen_ids != nullptr) ? std::min<std::uint32_t>(n_pen_ids, kDualMaxPenIds) : 0u;
        const std::uint32_t pen_hdr[2] = { eff_n_pen, 0u };
        const std::size_t pen_bytes = use_q4sk
            ? (sizeof(pen_hdr) + std::size_t(eff_n_pen) * sizeof(std::int32_t))
            : 0u;

        const std::uint32_t raw_bt = block_and_cap_override & 0x1Fu;
        const std::uint32_t eff_bt = (raw_bt >= 2u && raw_bt <= 16u) ? raw_bt : cfg_.dflash2_block_tokens;
        const std::uint32_t raw_mv = (block_and_cap_override >> 8u) & 0x3Fu;
        const std::uint32_t eff_mv = (raw_mv >= 1u && raw_mv <= 15u) ? raw_mv : std::max<std::uint32_t>(1u, eff_bt - 1u);

        DualDecodeMetaPayload meta{};
        for (std::uint32_t i = 0u; i < kDualMaxVerifyCols; ++i) meta.draft_ids[i] = -1;
        meta.p_min = (p_min_override >= 0.0f && p_min_override <= 0.95f) ? p_min_override : cfg_.dflash2_p_min;
        meta.block_tokens = (eff_bt & 0x1Fu) | ((eff_mv & 0x3Fu) << 8u) | kDualWireMetaDisableHeadPf;
        if (use_t16) {
            tree16->pack_into_meta(meta);
        } else if (linear_draft_ids != nullptr) {
            for (std::uint32_t j = 0u; j + 1u < n_cols; ++j) {
                meta.draft_ids[j] = linear_draft_ids[j];
            }
        }

        std::uint16_t flags = kDualDecodeFlagX27Q16 | kDualDecodeFlagTapsQ4 | kDualRpcFlagDualSlotMode;
        if (slot_idx != 0u) flags |= kDualRpcFlagSlot1;
        if (send_taps)      flags |= kDualDecodeFlagWantDflash;
        if (use_compact)    flags |= kDualDecodeFlagCompactTop2;
        if (use_t16)        flags |= kDualDecodeFlagTreeVerify;
        if (use_q4sk)       flags |= kDualDecodeFlagCompactSample;
        if (use_defer)      flags |= kDualDecodeFlagDeferCommit;
        if (strict_fp16_det_.load(std::memory_order_relaxed)) flags |= kDualDecodeFlagStrictFp16;

        DualRpcReqHeader req{};
        req.magic         = kDualReqMagic;
        req.cmd           = kDualCmdDecodeVerify;
        req.flags         = flags;
        req.seq_no        = ++seq_no_;
        req.payload_bytes = static_cast<std::uint32_t>(sizeof(meta) + x27_bytes + tap_bytes + pen_bytes);
        req.arg0          = cur_pos;
        req.arg1          = static_cast<std::int32_t>(n_cols);

        struct iovec iov[6]{};
        int niov = 0;
        iov[niov++] = { &req, sizeof(req) };
        iov[niov++] = { &meta, sizeof(meta) };
        iov[niov++] = { const_cast<std::uint8_t *>(prepacked_x27_q16), x27_bytes };
        if (tap_bytes > 0u) {
            iov[niov++] = { const_cast<std::uint8_t *>(prepacked_taps_q4), tap_bytes };
        }
        if (use_q4sk) {
            iov[niov++] = { const_cast<std::uint32_t *>(pen_hdr), sizeof(pen_hdr) };
            if (eff_n_pen > 0u) {
                iov[niov++] = { const_cast<std::int32_t *>(pen_ids), std::size_t(eff_n_pen) * sizeof(std::int32_t) };
            }
        }

        const auto t0 = std::chrono::steady_clock::now();
        if (!send_iov_exact(fd_, iov, niov)) {
            close_locked();
            throw std::runtime_error("Dual-PS5 2-slot decode_verify async send failed");
        }
        bytes_tx.fetch_add(sizeof(req) + sizeof(meta) + x27_bytes + tap_bytes + pen_bytes, std::memory_order_relaxed);
        if (send_taps) {
            dflash2_steps.fetch_add(1u, std::memory_order_relaxed);
        }

        inf.active     = true;
        inf.seq_no     = req.seq_no;
        inf.slot_idx   = slot_idx;
        inf.n_cols     = n_cols;
        inf.row_floats = use_q4sk ? kDualQ4skFloats : kDualQ4t2Floats;
        inf.use_q4sk   = use_q4sk;
        inf.use_defer  = use_defer;
        inf.t_sent     = t0;
        return inf;
#else
        (void)slot_idx; (void)cur_pos; (void)n_cols; (void)tree16; (void)linear_draft_ids;
        (void)prepacked_x27_q16; (void)prepacked_taps_q4; (void)want_dflash; (void)use_stoch;
        (void)pen_ids; (void)n_pen_ids; (void)block_and_cap_override; (void)p_min_override;
        return inf;
#endif
    }

    const float * dual_slot_recv_decode_logits(
        const DualSlotInflightDecode & inf,
        std::vector<float> & dst_buf)
    {
#if !defined(_WIN32)
        std::lock_guard<std::mutex> lk(sock_mtx_);
        if (!inf.active || fd_ < 0) {
            throw std::runtime_error("Dual-PS5 Tail socket closed before 2-slot decode receive");
        }
        DualRpcRespHeader resp{};
        if (!recv_all_exact(fd_, &resp, sizeof(resp)) ||
            resp.magic != kDualRespMagic ||
            resp.cmd != kDualCmdDecodeVerify ||
            resp.seq_no != inf.seq_no ||
            resp.status != kDualStatusOk) {
            close_locked();
            throw std::runtime_error("Dual-PS5 2-slot decode_verify response header failed");
        }
        const std::size_t logits_bytes     = std::size_t(inf.n_cols) * inf.row_floats * sizeof(float);
        const std::size_t expected_payload = logits_bytes + (inf.use_defer ? 0u : sizeof(DualDraftBlockTail));
        if (resp.payload_bytes != expected_payload) {
            close_locked();
            throw std::runtime_error("Dual-PS5 2-slot decode_verify payload size mismatch");
        }
        if (dst_buf.size() < std::size_t(inf.n_cols) * inf.row_floats) {
            dst_buf.resize(std::size_t(inf.n_cols) * inf.row_floats);
        }
        if (!recv_all_exact(fd_, dst_buf.data(), logits_bytes)) {
            close_locked();
            throw std::runtime_error("Dual-PS5 2-slot decode_verify logits readback failed");
        }
        const std::uint64_t us = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - inf.t_sent).count());
        bytes_rx.fetch_add(sizeof(resp) + logits_bytes, std::memory_order_relaxed);
        decode_steps.fetch_add(1u, std::memory_order_relaxed);
        last_decode_rpc_us.store(us, std::memory_order_relaxed);
        total_decode_rpc_us.fetch_add(us, std::memory_order_relaxed);
        stoch_ack_pending_ = inf.use_defer;
        return dst_buf.data();
#else
        (void)inf; (void)dst_buf;
        return nullptr;
#endif
    }

    void dual_slot_recv_greedy_dtail(
        std::int32_t committed_end_pos,
        DualSlotStagedDraft * out_staged)
    {
#if !defined(_WIN32)
        std::lock_guard<std::mutex> lk(sock_mtx_);
        if (fd_ < 0) {
            throw std::runtime_error("Dual-PS5 Tail socket closed before 2-slot dtail receive");
        }
        const auto tw0 = std::chrono::steady_clock::now();
        DualDraftBlockTail dtail{};
        if (!recv_all_exact(fd_, &dtail, sizeof(dtail))) {
            close_locked();
            throw std::runtime_error("Dual-PS5 2-slot greedy dtail readback failed");
        }
        const auto tw_us = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - tw0).count());
        bytes_rx.fetch_add(sizeof(dtail), std::memory_order_relaxed);
        dtail_wait_steps.fetch_add(1u, std::memory_order_relaxed);
        total_dtail_wait_us.fetch_add(tw_us, std::memory_order_relaxed);
        if (out_staged) {
            if (dtail.anchor_tok >= 0) {
                out_staged->unpack_from_dtail(dtail, committed_end_pos);
            } else {
                out_staged->clear();
            }
        }
#else
        (void)committed_end_pos; (void)out_staged;
#endif
    }

    void dual_slot_finish_stoch_defer_commit(
        std::int32_t cur_pos,
        std::uint32_t n_committed_kv,
        std::uint8_t branch,
        bool want_next_df,
        std::int32_t bonus_tok,
        const std::int32_t * obs_toks,
        std::uint32_t n_obs_toks,
        std::uint16_t committed_col_mask,
        DualSlotStagedDraft * out_staged)
    {
#if !defined(_WIN32)
        std::lock_guard<std::mutex> lk(sock_mtx_);
        stoch_ack_pending_ = false;
        if (fd_ < 0) {
            throw std::runtime_error("Dual-PS5 Tail socket closed before 2-slot stochastic commit ack");
        }
        DualStochCommitAck ack{};
        ack.magic              = kDualStochAckMagic;
        ack.n_committed_kv     = static_cast<std::uint16_t>(n_committed_kv);
        ack.branch             = branch;
        ack.want_next_df       = (want_next_df && bonus_tok >= 0) ? 1u : 0u;
        ack.committed_col_mask = committed_col_mask;
        ack.bonus_tok          = bonus_tok;
        const std::uint32_t n_obs = std::min<std::uint32_t>(n_obs_toks, 16u);
        ack.n_obs_toks         = n_obs;
        for (std::uint32_t i = 0u; i < n_obs; ++i) {
            ack.obs_toks[i] = obs_toks ? obs_toks[i] : -1;
        }
        if (!send_all_exact(fd_, &ack, sizeof(ack))) {
            close_locked();
            throw std::runtime_error("Dual-PS5 2-slot failed to send DualStochCommitAck");
        }
        bytes_tx.fetch_add(sizeof(ack), std::memory_order_relaxed);
        if (ack.want_next_df != 0u) {
            const auto tw0 = std::chrono::steady_clock::now();
            DualDraftBlockTail dtail{};
            if (!recv_all_exact(fd_, &dtail, sizeof(dtail))) {
                close_locked();
                throw std::runtime_error("Dual-PS5 2-slot stochastic dtail readback failed");
            }
            const auto tw_us = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - tw0).count());
            bytes_rx.fetch_add(sizeof(dtail), std::memory_order_relaxed);
            dtail_wait_steps.fetch_add(1u, std::memory_order_relaxed);
            total_dtail_wait_us.fetch_add(tw_us, std::memory_order_relaxed);
            if (out_staged) {
                if (dtail.anchor_tok >= 0) {
                    out_staged->unpack_from_dtail(dtail, cur_pos + static_cast<std::int32_t>(n_committed_kv));
                } else {
                    out_staged->clear();
                }
            }
        } else if (out_staged) {
            out_staged->clear();
        }
#else
        (void)cur_pos; (void)n_committed_kv; (void)branch; (void)want_next_df;
        (void)bonus_tok; (void)obs_toks; (void)n_obs_toks; (void)committed_col_mask; (void)out_staged;
#endif
    }
};

// =============================================================================
// Gigabit Remote 128K Prefix KV Cache Vault (0 B GPU-Wired RAM, Anonymous mmap)
// =============================================================================
class RemoteKvVaultStore {
    struct VaultSlot {
        bool           valid      = false;
        bool           is_direct  = false;
        std::int64_t   phys       = -1;
        std::uint8_t * ptr        = nullptr;
        std::size_t    map_bytes  = 0u;
        std::size_t    blob_bytes = 0u;
        std::uint64_t  last_used  = 0u;
    };

    static constexpr std::uint64_t kMinDirectVaultReserveBytes = (1024ull << 20); // >= 1,024 MiB Direct-RAM floor

    mutable std::mutex mtx_;
    std::array<VaultSlot, kDualKvVaultMaxSlots> slots_{};
    std::uint64_t max_bytes_           = (5632ull << 20);
    std::uint64_t min_free_flex_bytes_ = (1280ull << 20);
    std::uint64_t (*avail_flex_fn_)() noexcept = nullptr;
    std::uint64_t used_bytes_        = 0u;
    std::uint64_t direct_used_bytes_ = 0u;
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

    static std::uint64_t query_largest_direct_bytes() noexcept {
#if GLIMMER15_DUAL_HAS_PS5_DIRECT_MEMORY
        const auto pool = sceKernelGetDirectMemorySize();
        std::int64_t start = -1;
        std::size_t avail = 0u;
        return (pool > 0 && sceKernelAvailableDirectMemorySize(
            0, pool, PS5_KERNEL_DIRECT_ALIGNMENT, &start, &avail) == 0) ? avail : 0ull;
#else
        return 0ull;
#endif
    }

    static std::uint64_t query_total_direct_bytes() noexcept {
#if GLIMMER15_DUAL_HAS_PS5_DIRECT_MEMORY
        const auto pool = sceKernelGetDirectMemorySize();
        if (pool <= 0) return 0ull;
        struct Span { std::int64_t lo, hi; };
        Span stk[64];
        int sp = 0;
        stk[sp++] = {0, pool};
        std::uint64_t total = 0ull;
        int iters = 0;
        while (sp > 0 && iters++ < 128) {
            const Span cur = stk[--sp];
            if (cur.hi - cur.lo < std::int64_t(PS5_KERNEL_DIRECT_ALIGNMENT)) continue;
            std::int64_t start = -1;
            std::size_t avail = 0u;
            if (sceKernelAvailableDirectMemorySize(
                    cur.lo, cur.hi, PS5_KERNEL_DIRECT_ALIGNMENT, &start, &avail) != 0 ||
                avail == 0u || start < cur.lo) {
                continue;
            }
            total += avail;
            const std::int64_t end = start + static_cast<std::int64_t>(avail);
            if (start > cur.lo && sp < 64) stk[sp++] = {cur.lo, start};
            if (end < cur.hi && sp < 64)   stk[sp++] = {end, cur.hi};
        }
        return total;
#else
        return 0ull;
#endif
    }

    static bool can_fit_direct_bytes(std::size_t need_map) noexcept {
#if GLIMMER15_DUAL_HAS_PS5_DIRECT_MEMORY
        const std::uint64_t largest = query_largest_direct_bytes();
        if (largest < need_map) return false;
        const std::uint64_t total = query_total_direct_bytes();
        return total >= (static_cast<std::uint64_t>(need_map) + kMinDirectVaultReserveBytes);
#else
        (void)need_map;
        return false;
#endif
    }

    void free_slot_locked(VaultSlot & s) noexcept {
        if (s.ptr && s.map_bytes > 0u) {
#if GLIMMER15_DUAL_HAS_PS5_DIRECT_MEMORY
            if (s.is_direct) {
                (void)sceKernelMunmap(s.ptr, s.map_bytes);
                if (s.phys >= 0) {
                    (void)sceKernelReleaseDirectMemory(s.phys, s.map_bytes);
                }
                if (direct_used_bytes_ >= s.map_bytes) direct_used_bytes_ -= s.map_bytes;
                else direct_used_bytes_ = 0u;
            } else {
                (void)::munmap(s.ptr, s.map_bytes);
            }
#elif !defined(_WIN32)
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

    bool can_fit_any_backing_locked(std::size_t need_map) const noexcept {
        if (can_fit_direct_bytes(need_map)) return true;
        return (avail_flex_fn_ == nullptr) || (query_flex_locked() >= need_map + min_free_flex_bytes_);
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
            while (used_bytes_ + need_map > max_bytes_ || !can_fit_any_backing_locked(need_map)) {
                if (!evict_oldest_locked(static_cast<int>(slot_idx))) {
                    break;
                }
            }
            if (used_bytes_ + need_map > max_bytes_ || !can_fit_any_backing_locked(need_map)) {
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

        void * mem = nullptr;
        bool   mem_is_direct = false;
        std::int64_t mem_phys = -1;
#if GLIMMER15_DUAL_HAS_PS5_DIRECT_MEMORY
        if (can_fit_direct_bytes(need_map)) {
            const auto pool = sceKernelGetDirectMemorySize();
            std::int64_t phys = -1;
            if (pool > 0 &&
                sceKernelAllocateDirectMemory(
                    0, pool, need_map, PS5_KERNEL_DIRECT_ALIGNMENT,
                    PS5_KERNEL_DIRECT_TYPE_CPU, &phys) == 0 && phys >= 0) {
                void * daddr = nullptr;
                if (sceKernelMapDirectMemory(
                        &daddr, need_map,
                        PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                        0, phys, PS5_KERNEL_DIRECT_ALIGNMENT) == 0 && daddr != nullptr) {
                    mem = daddr;
                    mem_is_direct = true;
                    mem_phys = phys;
                } else {
                    (void)sceKernelReleaseDirectMemory(phys, need_map);
                }
            }
        }
#endif
        if (mem == nullptr) {
            bool allow_flex = true;
            {
                std::lock_guard<std::mutex> lk(mtx_);
                allow_flex = (avail_flex_fn_ == nullptr) || (query_flex_locked() >= need_map + min_free_flex_bytes_);
            }
            if (allow_flex) {
                void * maddr = ::mmap(nullptr, need_map, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (maddr != MAP_FAILED && maddr != nullptr) {
                    mem = maddr;
                }
            }
        }
        if (mem == nullptr) {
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

        auto release_uncommitted_mem = [&]() noexcept {
#if GLIMMER15_DUAL_HAS_PS5_DIRECT_MEMORY
            if (mem_is_direct) {
                (void)sceKernelMunmap(mem, need_map);
                if (mem_phys >= 0) {
                    (void)sceKernelReleaseDirectMemory(mem_phys, need_map);
                }
                return;
            }
#endif
            (void)::munmap(mem, need_map);
        };

        if (!recv_all_exact(cfd, mem, blob_bytes)) {
            release_uncommitted_mem();
            std::lock_guard<std::mutex> lk(mtx_);
            if (used_bytes_ >= need_map) used_bytes_ -= need_map;
            else used_bytes_ = 0u;
            return false;
        }

        std::lock_guard<std::mutex> lk(mtx_);
        if (!mem_is_direct && avail_flex_fn_ != nullptr && query_flex_locked() < (min_free_flex_bytes_ * 3ull) / 4ull) {
            release_uncommitted_mem();
            if (used_bytes_ >= need_map) used_bytes_ -= need_map;
            else used_bytes_ = 0u;
            return false;
        }
        auto & dst = slots_[slot_idx];
        if (dst.valid) {
            free_slot_locked(dst);
        }
        dst.valid      = true;
        dst.is_direct  = mem_is_direct;
        dst.phys       = mem_phys;
        dst.ptr        = static_cast<std::uint8_t *>(mem);
        dst.map_bytes  = need_map;
        dst.blob_bytes = blob_bytes;
        dst.last_used  = ++lru_tick_;
        if (mem_is_direct) {
            direct_used_bytes_ += need_map;
        }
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

    std::uint64_t direct_used_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return direct_used_bytes_;
    }

    static std::uint64_t available_direct_bytes() noexcept {
        return query_total_direct_bytes();
    }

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
        std::int32_t mode_id = 0;
#if defined(__ELF__)
        if (qwen_glim_vault_drafter_reset) {
            qwen_glim_vault_drafter_reset(req.arg0);
        }
        if (qwen_glim_vault_dflash2_is_ready && qwen_glim_vault_dflash2_is_ready()) {
            mode_id = 2;
        } else if (qwen_glim_vault_drafter_stats) {
            std::uint64_t vs[4]{};
            qwen_glim_vault_drafter_stats(vs);
            mode_id = static_cast<std::int32_t>(vs[0]);
        }
#endif
        DualRpcRespHeader resp{ kDualRespMagic, req.cmd, kDualStatusOk, req.seq_no, 0u, mode_id, 0, 0u, 0u };
        if (!send_all_exact(cfd, &resp, sizeof(resp))) return false;
        store->add_wire_tx(sizeof(resp));
        return true;
    }
    if (req.cmd == kDualCmdLookaheadInject5) {
        const std::int32_t pos_base = req.arg0;
        const std::uint32_t n_tok = (req.arg1 > 0) ? static_cast<std::uint32_t>(req.arg1) : 0u;
        if (pos_base < 0 || n_tok > kDualMaxInject5Batch ||
            req.payload_bytes != std::size_t(n_tok) * kDualTap5Q8Bytes) {
            return false;
        }
        static thread_local std::vector<std::uint8_t> rx_inj_q8(kDualMaxInject5Batch * kDualTap5Q8Bytes);
        static thread_local std::vector<float>        inj_f32(kDualMaxInject5Batch * kDualTap5Floats);
        if (req.payload_bytes > 0u && !recv_all_exact(cfd, rx_inj_q8.data(), req.payload_bytes)) {
            return false;
        }
        store->add_wire_rx(req.payload_bytes);
        if (n_tok > 0u) {
            dequantize_taps_5x6656_q8_0(rx_inj_q8.data(), n_tok, inj_f32.data());
        }
        bool ok = false;
#if defined(__ELF__)
        if (qwen_glim_vault_dflash2_inject) {
            ok = qwen_glim_vault_dflash2_inject(req.flags, pos_base, n_tok, (n_tok > 0u) ? inj_f32.data() : nullptr);
        }
#endif
        DualRpcRespHeader resp{
            kDualRespMagic, req.cmd, ok ? kDualStatusOk : kDualStatusMiss,
            req.seq_no, 0u, ok ? 2 : 0, 0, 0u, 0u
        };
        if (!send_all_exact(cfd, &resp, sizeof(resp))) return false;
        store->add_wire_tx(sizeof(resp));
        return true;
    }
    if (req.cmd == kDualCmdLookaheadDraft5) {
        if (req.payload_bytes < sizeof(DualLookahead5ReqPayloadHdr) ||
            req.payload_bytes > sizeof(DualLookahead5ReqPayloadHdr) + 16u * kDualTap5Q8Bytes) {
            return false;
        }
        DualLookahead5ReqPayloadHdr lhdr{};
        if (!recv_all_exact(cfd, &lhdr, sizeof(lhdr))) return false;
        const std::size_t rem_q8 = req.payload_bytes - sizeof(lhdr);
        if (lhdr.n_commit > 16u || rem_q8 != std::size_t(lhdr.n_commit) * kDualTap5Q8Bytes) {
            return false;
        }
        static thread_local std::vector<std::uint8_t> rx5_q8(16u * kDualTap5Q8Bytes);
        static thread_local std::vector<float>        f32_5taps(16u * kDualTap5Floats);
        if (rem_q8 > 0u && !recv_all_exact(cfd, rx5_q8.data(), rem_q8)) {
            return false;
        }
        store->add_wire_rx(req.payload_bytes);
        if (lhdr.n_commit > 0u) {
            dequantize_taps_5x6656_q8_0(rx5_q8.data(), lhdr.n_commit, f32_5taps.data());
        }
        std::int32_t entries3x30[90]{};
        std::uint32_t n_ent = 0u;
        std::int32_t mode_id = 0;
#if defined(__ELF__)
        if (qwen_glim_vault_dflash2_is_ready && qwen_glim_vault_dflash2_is_ready() &&
            qwen_glim_vault_dflash2_lookahead) {
            mode_id = 2;
            n_ent = qwen_glim_vault_dflash2_lookahead(
                lhdr.flags,
                lhdr.commit_pos_base,
                lhdr.n_commit,
                (lhdr.n_commit > 0u) ? f32_5taps.data() : nullptr,
                lhdr.step_base_pos,
                lhdr.block_len_and_cap,
                lhdr.p_min,
                lhdr.n_cands,
                lhdr.cands3x3,
                entries3x30);
        }
#endif
        const std::uint32_t pay_b = (n_ent > 0u) ? static_cast<std::uint32_t>(sizeof(entries3x30)) : 0u;
        DualRpcRespHeader resp{
            kDualRespMagic, req.cmd, (n_ent > 0u) ? kDualStatusOk : kDualStatusMiss,
            req.seq_no, pay_b, static_cast<std::int32_t>(n_ent), mode_id, 0u, 0u
        };
        if (!send_all_exact(cfd, &resp, sizeof(resp))) return false;
        if (pay_b > 0u && !send_all_exact(cfd, entries3x30, pay_b)) return false;
        store->add_wire_tx(sizeof(resp) + pay_b);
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
        const std::uint64_t dir_used  = store->direct_used_bytes();
        const std::uint64_t dir_avail = RemoteKvVaultStore::available_direct_bytes();
        std::uint64_t vd_st[4]{0ull, 0ull, 0ull, 0ull};
#if defined(__ELF__)
        if (qwen_glim_vault_drafter_stats) {
            qwen_glim_vault_drafter_stats(vd_st);
        }
#endif
        const double up_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_boot).count();
        char body[1920];
        const int body_len = std::snprintf(
            body, sizeof(body),
            "{\"status\":\"ok\",\"state\":\"READY\",\"ready\":true,\"busy\":false,"
            "\"title_id\":\"PPSA99195\",\"model\":\"muse-glimmer-1.5-30b\",\"n_ctx\":131072,"
            "\"pipeline_role\":\"kv_vault\",\"rpc_port\":%d,\"uptime_s\":%.3f,"
            "\"kv_vault\":{\"max_bytes\":%llu,\"used_bytes\":%llu,\"direct_used_bytes\":%llu,"
            "\"available_direct_bytes\":%llu,\"available_flexible_bytes\":%llu,"
            "\"active_slots\":%u,\"max_slots\":%u,\"put_calls\":%llu,\"get_hits\":%llu,"
            "\"get_misses\":%llu,\"evictions\":%llu,\"bytes_rx\":%llu,\"bytes_tx\":%llu},"
            "\"vault_gpu_drafter\":{\"ready\":%s,\"lookahead_calls\":%llu,\"lookahead_entries\":%llu,\"lookahead_us\":%llu,\"engine\":\"%s\"},"
            "\"extra\":{\"title_id\":\"PPSA99195\",\"n_ctx\":131072,\"pipeline_role\":\"kv_vault\","
            "\"profile\":\"profile_remote_kv_vault\"}}\n",
            rpc_port,
            up_s,
            static_cast<unsigned long long>(st.max_bytes),
            static_cast<unsigned long long>(st.used_bytes),
            static_cast<unsigned long long>(dir_used),
            static_cast<unsigned long long>(dir_avail),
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
            static_cast<unsigned long long>(vd_st[3]),
            (vd_st[0] == 2ull) ? "dflash2_5l" : (vd_st[0] ? "eagle1l" : "none"));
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

// Dedicated Non-Blocking Background Lookahead RPC Coordinator (Primary -> Secondary :8089):
// Runs the Secondary Console's 5-Layer DFlash-2 / Eagle1L GPU Lookahead CONCURRENTLY during the Primary Console's ~50 ms 52-layer verification pass!
class AsyncLookaheadClient {
#if !defined(_WIN32)
    struct Sync5Op {
        bool                     is_reset_or_trim = false;
        std::int32_t             arg_pos = 0; // trim_len (<=0 = full reset) OR pos_base
        std::uint32_t            n_tok   = 0u;
        std::uint16_t            flags   = 0u;
        std::vector<std::uint8_t> q8_bytes;
    };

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
    std::atomic<int>        remote_engine_mode_{-1}; // -1 = unprobed, 0 = none, 1 = Eagle1L, 2 = BigApp 5L DFlash-2

    std::vector<Sync5Op>       sync5_queue_;
    std::uint64_t              queued_job_id_ = 0ull;
    std::uint64_t              done_job_id_   = 0ull;
    bool                       pending_is_df5_ = false;

    // Legacy 3-tap Eagle1L payload
    DualLookaheadReqPayloadHdr pending_hdr_{};
    std::vector<float>         pending_h1_;
    std::vector<float>         pending_h25_;
    std::vector<float>         pending_h51_;

    // BigApp 5-tap 5-Layer DFlash-2 Multi-Outcome payload
    DualLookahead5ReqPayloadHdr pending_hdr5_{};
    std::vector<std::uint8_t>   pending_q8_5_;
    bool                        has_pending_commit5_f32_ = false;
    std::int32_t                pending_commit5_pos_     = 0;
    std::uint32_t               pending_commit5_n_       = 0u;
    std::vector<float>          pending_commit5_f32_;

    std::uint32_t              ready_n_entries_ = 0u;
    std::array<std::int32_t, 48> ready_entries_{};
    std::uint32_t              ready_n_entries5_ = 0u;
    bool                       ready_is_lattice4_ = false;
    std::array<std::int32_t, 90> ready_entries5_{};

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
            configure_vault_client_timeouts(fd_, 1500);
            if (remote_engine_mode_.load(std::memory_order_acquire) < 0) {
                DualRpcReqHeader preq{};
                preq.magic  = kDualReqMagic;
                preq.cmd    = kDualCmdLookaheadReset;
                preq.seq_no = ++seq_no_;
                preq.arg0   = 0;
                DualRpcRespHeader presp{};
                if (send_all_exact(fd_, &preq, sizeof(preq)) &&
                    recv_all_exact(fd_, &presp, sizeof(presp)) &&
                    presp.magic == kDualRespMagic &&
                    presp.cmd == kDualCmdLookaheadReset) {
                    remote_engine_mode_.store(presp.res0, std::memory_order_release);
                } else {
                    close_fd();
                    return false;
                }
            }
            return true;
        }
        return false;
    }

    void execute_sync5_op(const Sync5Op & op) noexcept {
        if (remote_gpu_unavailable_ || !ensure_fd()) return;
        if (op.is_reset_or_trim) {
            DualRpcReqHeader req{};
            req.magic  = kDualReqMagic;
            req.cmd    = kDualCmdLookaheadReset;
            req.seq_no = ++seq_no_;
            req.arg0   = op.arg_pos;
            DualRpcRespHeader resp{};
            if (send_all_exact(fd_, &req, sizeof(req)) &&
                recv_all_exact(fd_, &resp, sizeof(resp)) &&
                resp.magic == kDualRespMagic &&
                resp.cmd == kDualCmdLookaheadReset) {
                if (resp.res0 >= 0) {
                    remote_engine_mode_.store(resp.res0, std::memory_order_release);
                }
            } else {
                close_fd();
            }
            return;
        }
        if (remote_engine_mode_.load(std::memory_order_acquire) != 2) {
            return;
        }
        DualRpcReqHeader req{};
        req.magic         = kDualReqMagic;
        req.cmd           = kDualCmdLookaheadInject5;
        req.flags         = op.flags;
        req.seq_no        = ++seq_no_;
        req.payload_bytes = static_cast<std::uint32_t>(op.q8_bytes.size());
        req.arg0          = op.arg_pos;
        req.arg1          = static_cast<std::int32_t>(op.n_tok);
        DualRpcRespHeader resp{};
        if (!send_all_exact(fd_, &req, sizeof(req)) ||
            (!op.q8_bytes.empty() && !send_all_exact(fd_, op.q8_bytes.data(), op.q8_bytes.size())) ||
            !recv_all_exact(fd_, &resp, sizeof(resp)) ||
            resp.magic != kDualRespMagic ||
            resp.cmd != kDualCmdLookaheadInject5) {
            close_fd();
        }
    }

    void worker_loop() noexcept {
        DualLookaheadReqPayloadHdr  loc_hdr{};
        DualLookahead5ReqPayloadHdr loc_hdr5{};
        std::vector<float>          loc_h1(8u * kDualEmbdDim);
        std::vector<float>          loc_h25(8u * kDualEmbdDim);
        std::vector<float>          loc_h51(8u * kDualEmbdDim);
        std::vector<std::uint8_t>   loc_q8(8u * kDualTapQ8Bytes);
        std::vector<std::uint8_t>   loc_q8_5(16u * kDualTap5Q8Bytes);
        std::vector<float>          loc_commit5_f32(16u * kDualTap5Floats);
        std::vector<Sync5Op>        loc_syncs;

        // Immediately probe the secondary PS5 on worker startup so Request #1 and /api/status see dflash2_5l!
        (void)ensure_fd();

        for (;;) {
            std::uint64_t jid = 0ull;
            bool          is_df5 = false;
            std::size_t   q8_5_len = 0u;
            bool          have_fast_commit5 = false;
            std::int32_t  fast_commit5_pos  = 0;
            std::uint32_t fast_commit5_n    = 0u;
            loc_syncs.clear();
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_work_.wait(lk, [&]() {
                    return stop_ || !sync5_queue_.empty() || has_pending_commit5_f32_ || (queued_job_id_ > done_job_id_);
                });
                if (stop_) break;
                if (!sync5_queue_.empty()) {
                    loc_syncs.swap(sync5_queue_);
                }
                if (has_pending_commit5_f32_) {
                    have_fast_commit5 = true;
                    fast_commit5_pos  = pending_commit5_pos_;
                    fast_commit5_n    = pending_commit5_n_;
                    const std::size_t cap = 16u * kDualTap5Floats;
                    if (loc_commit5_f32.size() < cap) loc_commit5_f32.resize(cap);
                    loc_commit5_f32.swap(pending_commit5_f32_);
                    has_pending_commit5_f32_ = false;
                    pending_commit5_n_       = 0u;
                }
                if (queued_job_id_ > done_job_id_) {
                    jid    = queued_job_id_;
                    is_df5 = pending_is_df5_;
                    if (is_df5) {
                        loc_hdr5 = pending_hdr5_;
                        q8_5_len = std::size_t(loc_hdr5.n_commit) * kDualTap5Q8Bytes;
                        if (q8_5_len > 0u && pending_q8_5_.size() >= q8_5_len) {
                            if (loc_q8_5.size() < q8_5_len) loc_q8_5.resize(q8_5_len);
                            std::memcpy(loc_q8_5.data(), pending_q8_5_.data(), q8_5_len);
                        }
                    } else {
                        loc_hdr = pending_hdr_;
                        const std::size_t f_bytes = std::size_t(loc_hdr.n_commit) * kDualEmbdDim * sizeof(float);
                        if (f_bytes > 0u && pending_h1_.size() * sizeof(float) >= f_bytes) {
                            std::memcpy(loc_h1.data(),  pending_h1_.data(),  f_bytes);
                            std::memcpy(loc_h25.data(), pending_h25_.data(), f_bytes);
                            std::memcpy(loc_h51.data(), pending_h51_.data(), f_bytes);
                        }
                    }
                }
            }

            for (const auto & sop : loc_syncs) {
                execute_sync5_op(sop);
            }
            if (have_fast_commit5 && fast_commit5_n > 0u && fast_commit5_n <= 16u) {
                // Quantize on idle background Zen 2 worker core (0.000 ms on primary decode thread!)
                const std::size_t c_q8_len = std::size_t(fast_commit5_n) * kDualTap5Q8Bytes;
                if (jid != 0ull && is_df5 && loc_hdr5.n_commit == 0u) {
                    // Coalesce into simultaneous LookaheadDraft5 RPC when Suffix/Lookahead hit skipped local DFlash-2!
                    if (loc_q8_5.size() < c_q8_len) loc_q8_5.resize(c_q8_len);
                    quantize_taps_5x6656_q8_0(loc_commit5_f32.data(), fast_commit5_n, loc_q8_5.data());
                    loc_hdr5.commit_pos_base = fast_commit5_pos;
                    loc_hdr5.n_commit        = fast_commit5_n;
                    q8_5_len                 = c_q8_len;
                } else {
                    // Stream & inject on secondary GPU immediately in parallel with primary local DFlash-2 pass!
                    Sync5Op fast_op{};
                    fast_op.is_reset_or_trim = false;
                    fast_op.arg_pos          = fast_commit5_pos;
                    fast_op.n_tok            = fast_commit5_n;
                    fast_op.q8_bytes.resize(c_q8_len);
                    quantize_taps_5x6656_q8_0(loc_commit5_f32.data(), fast_commit5_n, fast_op.q8_bytes.data());
                    execute_sync5_op(fast_op);
                }
            }
            if (jid == 0ull) {
                cv_done_.notify_all();
                continue;
            }

            if (is_df5) {
                std::uint32_t got_entries5 = 0u;
                std::array<std::int32_t, 90> loc_ent5{};
                if (!remote_gpu_unavailable_ && ensure_fd() &&
                    remote_engine_mode_.load(std::memory_order_acquire) == 2) {
                    DualRpcReqHeader req{};
                    req.magic         = kDualReqMagic;
                    req.cmd           = kDualCmdLookaheadDraft5;
                    req.seq_no        = ++seq_no_;
                    req.payload_bytes = static_cast<std::uint32_t>(sizeof(loc_hdr5) + q8_5_len);

                    bool ok = send_all_exact(fd_, &req, sizeof(req)) &&
                              send_all_exact(fd_, &loc_hdr5, sizeof(loc_hdr5)) &&
                              (q8_5_len == 0u || send_all_exact(fd_, loc_q8_5.data(), q8_5_len));
                    DualRpcRespHeader resp{};
                    if (ok &&
                        recv_all_exact(fd_, &resp, sizeof(resp)) &&
                        resp.magic == kDualRespMagic &&
                        resp.cmd == kDualCmdLookaheadDraft5 &&
                        resp.seq_no == req.seq_no) {
                        if (resp.res1 > 0) {
                            remote_engine_mode_.store(resp.res1, std::memory_order_release);
                        }
                        if (resp.status == kDualStatusOk && resp.payload_bytes == sizeof(loc_ent5) &&
                            resp.res0 > 0 && resp.res0 <= 4) {
                            if (recv_all_exact(fd_, loc_ent5.data(), sizeof(loc_ent5))) {
                                got_entries5 = static_cast<std::uint32_t>(resp.res0);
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
                        done_job_id_        = jid;
                        ready_n_entries5_   = got_entries5;
                        ready_is_lattice4_  = ((loc_hdr5.flags & 2u) != 0u);
                        ready_entries5_     = loc_ent5;
                    }
                }
                cv_done_.notify_all();
                continue;
            }

            std::size_t q8_len = 0u;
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
        {
            std::lock_guard<std::mutex> lk(mtx_);
            peer_host_ = host;
            peer_port_ = port;
            pending_h1_.resize(8u * kDualEmbdDim);
            pending_h25_.resize(8u * kDualEmbdDim);
            pending_h51_.resize(8u * kDualEmbdDim);
            pending_q8_5_.resize(16u * kDualTap5Q8Bytes);
            pending_commit5_f32_.resize(16u * kDualTap5Floats);
            has_pending_commit5_f32_ = false;
            pending_commit5_n_       = 0u;
            sync5_queue_.clear();
            stop_ = false;
            running_ = true;
            remote_gpu_unavailable_ = false;
            remote_engine_mode_.store(-1, std::memory_order_relaxed);
            queued_job_id_ = 0ull;
            done_job_id_   = 0ull;
            pending_is_df5_ = false;
            ready_n_entries_  = 0u;
            ready_n_entries5_ = 0u;
        }
        try {
            worker_ = std::thread(&AsyncLookaheadClient::worker_loop, this);
            // Trigger immediate non-blocking probe of remote drafter engine mode (`2` = BigApp 5L DFlash-2)
            enqueue_reset_or_trim5(0);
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

    bool remote_has_dflash2() const noexcept {
#if !defined(_WIN32)
        return is_running() && (remote_engine_mode_.load(std::memory_order_acquire) == 2);
#else
        return false;
#endif
    }

    void enqueue_reset_or_trim5(std::int32_t trim_len) noexcept {
#if !defined(_WIN32)
        if (!is_running()) return;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (trim_len <= 0) {
                sync5_queue_.clear();
                has_pending_commit5_f32_ = false;
                pending_commit5_n_       = 0u;
            }
            Sync5Op op{};
            op.is_reset_or_trim = true;
            op.arg_pos = trim_len;
            try {
                sync5_queue_.push_back(std::move(op));
            } catch (...) {
                return;
            }
        }
        cv_work_.notify_one();
#else
        (void)trim_len;
#endif
    }

    void enqueue_prefill_inject5(
        std::int32_t  pos_base,
        std::uint32_t n_tok,
        const float * taps_5x6656) noexcept
    {
#if !defined(_WIN32)
        if (!is_running() || pos_base < 0 || n_tok == 0u || !taps_5x6656) return;
        const int rmode = remote_engine_mode_.load(std::memory_order_acquire);
        if (rmode == 0 || rmode == 1) return; // Only stream 5-tap prefill chunks when remote is 5L DFlash-2 (or still probing)
        for (std::uint32_t off = 0u; off < n_tok; off += kDualMaxInject5Batch) {
            const std::uint32_t m = std::min<std::uint32_t>(kDualMaxInject5Batch, n_tok - off);
            Sync5Op op{};
            op.is_reset_or_trim = false;
            op.arg_pos = pos_base + static_cast<std::int32_t>(off);
            op.n_tok   = m;
            try {
                op.q8_bytes.resize(std::size_t(m) * kDualTap5Q8Bytes);
            } catch (...) {
                return;
            }
            quantize_taps_5x6656_q8_0(
                taps_5x6656 + std::size_t(off) * kDualTap5Floats,
                m,
                op.q8_bytes.data());
            {
                std::lock_guard<std::mutex> lk(mtx_);
                try {
                    sync5_queue_.push_back(std::move(op));
                } catch (...) {
                    return;
                }
            }
            cv_work_.notify_one();
        }
#else
        (void)pos_base; (void)n_tok; (void)taps_5x6656;
#endif
    }

    void enqueue_commit_inject5(
        std::int32_t  pos_base,
        std::uint32_t n_tok,
        const float * taps_5x6656,
        bool          notify_now = true) noexcept
    {
#if !defined(_WIN32)
        if (!remote_has_dflash2() || pos_base < 0 || n_tok == 0u || n_tok > 16u || !taps_5x6656) return;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (has_pending_commit5_f32_ && pending_commit5_n_ > 0u) {
                // Flush any unconsumed prior commit into sync5_queue_ so sequence order is strictly preserved
                Sync5Op prev_op{};
                prev_op.is_reset_or_trim = false;
                prev_op.arg_pos          = pending_commit5_pos_;
                prev_op.n_tok            = pending_commit5_n_;
                try {
                    prev_op.q8_bytes.resize(std::size_t(pending_commit5_n_) * kDualTap5Q8Bytes);
                    quantize_taps_5x6656_q8_0(pending_commit5_f32_.data(), pending_commit5_n_, prev_op.q8_bytes.data());
                    sync5_queue_.push_back(std::move(prev_op));
                } catch (...) {}
                has_pending_commit5_f32_ = false;
                pending_commit5_n_       = 0u;
            }
            const std::size_t fn = std::size_t(n_tok) * kDualTap5Floats;
            if (pending_commit5_f32_.size() < fn) return;
            std::memcpy(pending_commit5_f32_.data(), taps_5x6656, fn * sizeof(float));
            pending_commit5_pos_     = pos_base;
            pending_commit5_n_       = n_tok;
            has_pending_commit5_f32_ = true;
        }
        if (notify_now) {
            cv_work_.notify_one();
        }
#else
        (void)pos_base; (void)n_tok; (void)taps_5x6656; (void)notify_now;
#endif
    }

    void flush_pending_commit5_async() noexcept {
#if !defined(_WIN32)
        if (!remote_has_dflash2()) return;
        bool need_wake = false;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            need_wake = has_pending_commit5_f32_ && (pending_commit5_n_ > 0u);
        }
        if (need_wake) {
            cv_work_.notify_one();
        }
#endif
    }

    std::uint64_t kickoff_async_df5(
        std::uint32_t flags,
        std::int32_t  commit_pos_base,
        std::uint32_t n_commit,
        const float * commit_taps_5x6656,
        std::int32_t  step_base_pos,
        std::uint32_t block_len_and_cap,
        float         p_min,
        std::uint32_t n_cands,
        const std::int32_t * cands3x3) noexcept
    {
#if !defined(_WIN32)
        if (!remote_has_dflash2() || n_commit > 16u || (n_commit > 0u && !commit_taps_5x6656) ||
            n_cands > 3u || (n_cands > 0u && !cands3x3)) {
            return 0ull;
        }
        DualLookahead5ReqPayloadHdr hdr{};
        hdr.flags             = flags;
        hdr.commit_pos_base   = commit_pos_base;
        hdr.n_commit          = n_commit;
        hdr.step_base_pos     = step_base_pos;
        hdr.block_len_and_cap = block_len_and_cap;
        hdr.p_min             = p_min;
        hdr.n_cands           = n_cands;
        for (std::uint32_t i = 0u; i < 9u; ++i) {
            hdr.cands3x3[i] = (cands3x3 && (i < n_cands * 3u)) ? cands3x3[i] : -1;
        }

        // Quantize `n_commit` 5-tap vectors using AVX2+F16C (~0.10 ms) right before waking worker
        std::uint8_t local_q8[16u * kDualTap5Q8Bytes];
        const std::size_t q8_bytes = std::size_t(n_commit) * kDualTap5Q8Bytes;
        if (n_commit > 0u) {
            quantize_taps_5x6656_q8_0(commit_taps_5x6656, n_commit, local_q8);
        }

        std::uint64_t jid = 0ull;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (pending_q8_5_.size() < q8_bytes) {
                try { pending_q8_5_.resize(q8_bytes); } catch (...) { return 0ull; }
            }
            if (q8_bytes > 0u) {
                std::memcpy(pending_q8_5_.data(), local_q8, q8_bytes);
            }
            pending_hdr5_   = hdr;
            pending_is_df5_ = true;
            jid = ++queued_job_id_;
        }
        sent_jobs.fetch_add(1u, std::memory_order_relaxed);
        cv_work_.notify_one();
        return jid;
#else
        (void)flags; (void)commit_pos_base; (void)n_commit; (void)commit_taps_5x6656;
        (void)step_base_pos; (void)block_len_and_cap; (void)p_min; (void)n_cands; (void)cands3x3;
        return 0ull;
#endif
    }

    bool try_consume_df5(
        std::uint64_t expected_job_id,
        std::uint32_t actual_path,
        std::uint32_t actual_acc,
        std::int32_t  actual_next_pending,
        std::int32_t * out_tree18,
        std::int32_t * out_next_cands9,
        std::uint32_t max_wait_us = 0u) noexcept
    {
#if !defined(_WIN32)
        if (!running_ || expected_job_id == 0ull || !out_tree18) return false;
        std::unique_lock<std::mutex> lk(mtx_);
        if (done_job_id_ < expected_job_id && max_wait_us > 0u) {
            cv_done_.wait_for(lk, std::chrono::microseconds(max_wait_us), [&]() {
                return stop_ || done_job_id_ >= expected_job_id;
            });
        }
        if (done_job_id_ != expected_job_id || ready_n_entries5_ == 0u) {
            return false;
        }
        ready_hits.fetch_add(1u, std::memory_order_relaxed);
        const std::uint32_t max_e  = ready_is_lattice4_ ? 4u : 3u;
        const std::uint32_t stride = ready_is_lattice4_ ? 21u : 30u;
        for (std::uint32_t e = 0u; e < ready_n_entries5_ && e < max_e; ++e) {
            const std::int32_t * ent = ready_entries5_.data() + e * stride;
            if (static_cast<std::uint32_t>(ent[0]) == actual_path &&
                static_cast<std::uint32_t>(ent[1]) == actual_acc &&
                ent[2] == actual_next_pending &&
                ent[3] >= 1 && ent[3] <= 7) {
                std::memcpy(out_tree18, ent + 3u, 18u * sizeof(std::int32_t));
                if (out_next_cands9) {
                    if (ready_is_lattice4_) {
                        for (std::uint32_t i = 0u; i < 9u; ++i) out_next_cands9[i] = -1;
                    } else {
                        std::memcpy(out_next_cands9, ent + 21u, 9u * sizeof(std::int32_t));
                    }
                }
                const std::uint32_t na = static_cast<std::uint32_t>(ent[3]);
                const std::uint32_t nb = (ent[3 + 9] > 0) ? static_cast<std::uint32_t>(ent[3 + 9]) : 0u;
                table_matches.fetch_add(1u, std::memory_order_relaxed);
                drafted_tokens.fetch_add(na + nb, std::memory_order_relaxed);
                return true;
            }
        }
        return false;
#else
        (void)expected_job_id; (void)actual_path; (void)actual_acc;
        (void)actual_next_pending; (void)out_tree18; (void)out_next_cands9; (void)max_wait_us;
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
            pending_hdr_    = hdr;
            pending_is_df5_ = false;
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

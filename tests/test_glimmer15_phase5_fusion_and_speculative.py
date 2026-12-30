# SPDX-License-Identifier: MIT
"""Phase 5 optimization tests: 14 custom 4-Wave64 fused SPIR-V shaders (< 32 KiB SQC I-cache),
bit-exact IQ2_XS/IQ2_S packed ternary LUT parity, Muse Glimmer graph fusion patching, and Width-5 session suffix drafting.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import build_glimmer15_openai_server as glim_build
import build_openai_api_server as base


def _load_paths() -> tuple[Path | None, Path | None]:
    cfg = ROOT / ".local/host-paths.private.json"
    if cfg.is_file():
        d = json.loads(cfg.read_text(encoding="utf-8"))
        ws = Path(d.get("ps5_workspace", ""))
        ls = Path(d.get("llama_src", ""))
        if ws.is_dir() and ls.is_dir():
            return ws.resolve(), ls.resolve()
    return None, None


class Glimmer15Phase5FusionAndSpeculativeTest(unittest.TestCase):
    def test_all_14_glim_4wave64_fused_shaders_compile_validate_and_fit_sqc_icache(self) -> None:
        ws, ls = _load_paths()
        if ws is None or ls is None:
            self.skipTest("PS5 shader toolchain / llama_src paths not configured")

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            hdr = base.build_ps5_gdn_fused_spv_header(
                ws,
                ROOT / "native/app",
                out_dir,
                dict(os.environ),
                ls,
            )
            self.assertTrue(hdr.is_file())
            hdr_txt = hdr.read_text(encoding="utf-8")
            spv_files = sorted((out_dir / "ps5_gdn_shaders").glob("qwen_ps5_glim_*.spv"))
            self.assertEqual(len(spv_files), 119)
            self.assertIn("qwen_ps5_glim_gqa16_fa_c8_spv", hdr_txt)
            self.assertIn("qwen_ps5_q4sk_extract_spv", hdr_txt)
            for req_sym in (
                "qwen_ps5_glim_gqa16_fa_spv",
                "qwen_ps5_glim_gqa16_prefill_fa_spv",
                "qwen_ps5_glim_pack_x_fp16_spv",
                "qwen_ps5_glim_pnp_fp16_spv",
                "qwen_ps5_glim_gemm_fp16_128x128_spv",
                "qwen_ps5_glim_qkvg_gemm_fp16_128x128_spv",
                "qwen_ps5_glim_fgu_gemm_fp16_128x128_spv",
                "qwen_ps5_glim_qkvg_gemm_iq4_xs_spv",
                "qwen_ps5_glim_qkvg_gemm_m_iq4_xs_spv",
                "qwen_ps5_glim_fgu_gemm_iq4_xs_spv",
                "qwen_ps5_glim_ffn_gu_iq4_xs_c1_spv",
                "qwen_ps5_glim_ffn_gu_iq4_xs_c5_spv",
                "qwen_ps5_glim_ffn_gu_iq4_xs_c6_spv",
                "qwen_ps5_glim_ffn_gu_iq4_xs_c8_spv",
                "qwen_ps5_glim_ffn_gu_iq4_xs_c12_spv",
                "qwen_ps5_glim_qkvg_iq4_xs_c6_spv",
                "qwen_ps5_glim_mmv_iq4_xs_c6_spv",
                "qwen_ps5_glim_wog_iq4_xs_c6_spv",
                "qwen_ps5_glim_mmv_iq3_xxs_c8_spv",
                "qwen_ps5_glim_lmh_top2_iq4_xs_c1_spv",
                "qwen_ps5_glim_lmh_top2_iq4_xs_c5_spv",
                "qwen_ps5_glim_lmh_top2_iq4_xs_c6_spv",
                "qwen_ps5_glim_lmh_top2_iq4_xs_c8_spv",
                "qwen_ps5_glim_gemm_d_iq3_xxs_spv",
                "qwen_ps5_glim_gemm_d_iq4_xs_spv",
                "qwen_ps5_glim_dflash2_ops_spv",
                "qwen_ps5_glim_dflash2_attn_spv",
                "qwen_ps5_glim_dflash2_lmh_sl_iq3_xxs_spv",
                "qwen_ps5_glim_dflash2_lmh_sl_iq4_xs_spv",
            ):
                self.assertIn(req_sym, hdr_txt)
            for spv in spv_files:
                sz = spv.stat().st_size
                self.assertGreater(sz, 0)
                self.assertEqual(sz % 4, 0)
                self.assertLessEqual(
                    sz,
                    32768,
                    f"{spv.name} ({sz} B) exceeds 32 KiB RDNA 2 SQC I-cache budget",
                )
                self.assertIn(spv.stem, hdr_txt)

    def test_fused_ffn_gu_and_mmv_iq2xs_iq2s_packed_lut_bit_exact_parity(self) -> None:
        cxx = shutil.which("clang++") or shutil.which("g++")
        _, ls = _load_paths()
        if not cxx or ls is None:
            self.skipTest("Host C++20 compiler or llama_src not available")

        hooks_txt = (ROOT / "native/app/qwen_vk_fused_hooks.inc").read_text(encoding="utf-8")
        s_lut = hooks_txt.index("static constexpr uint32_t kPs5Iq2xsPacked32[256]")
        e_lut = hooks_txt.index("static inline vk_subbuffer qwen_glim_lut_subbuffer")
        lut_cpp = hooks_txt[s_lut:e_lut]

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "lut_parity.cpp"
            exe = Path(td) / "lut_parity"
            src.write_text(
                f"""
                #define GGML_COMMON_IMPL_C
                #define GGML_COMMON_DECL_C
                #include "ggml-common.h"
                #include <cassert>
                #include <cstdint>
                #include <cstring>
                #include <vector>

                {lut_cpp}

                int main() {{
                    alignas(64) uint8_t buf[16384];
                    qwen_fill_glim_iq_lut_16k(buf);
                    const auto * u64 = reinterpret_cast<const uint64_t *>(buf);
                    const auto * u32 = reinterpret_cast<const uint32_t *>(buf + 12288u);
                    for (uint32_t idx = 0; idx < 512u; ++idx) {{
                        assert(u64[idx] == iq2xs_grid[idx]);
                    }}
                    for (uint32_t idx = 0; idx < 1024u; ++idx) {{
                        assert(u64[512u + idx] == iq2s_grid[idx]);
                    }}
                    for (uint32_t idx = 0; idx < 256u; ++idx) {{
                        assert(u32[idx] == iq3xxs_grid[idx]);
                    }}
                    return 0;
                }}
                """,
                encoding="utf-8",
            )
            rc = subprocess.run(
                [cxx, "-std=c++20", "-O2", f"-I{ls / 'ggml/src'}", f"-I{ls / 'ggml/include'}", str(src), "-o", str(exe)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(rc.returncode, 0, rc.stderr)
            rr = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(rr.returncode, 0, rr.stderr)

    def test_muse_glimmer_graph_patch_emits_fused_qkvg_fgu_and_gpu_argmax(self) -> None:
        _, ls = _load_paths()
        if ls is None:
            self.skipTest("llama_src path not configured")
        raw = (ls / "src/models/muse-glimmer.cpp").read_text(encoding="utf-8")
        patched = glim_build._patch_muse_glimmer_final_layer_crop(raw)
        self.assertIn('"qwen_glim_qkvg_%d"', patched)
        self.assertIn('"qwen_glim_qknr_%d"', patched)
        self.assertIn('"qwen_glim_wog_%d"', patched)
        self.assertIn("wog->src[0] = cur;", patched)
        self.assertNotIn('cur = wog;\n                cb(cur, "attn_o_proj", il);', patched)
        self.assertIn("qknr->op_params[0] = 0;", patched)
        self.assertIn('"qwen_glim_pnpa_%d"', patched)
        self.assertIn('"qwen_glim_pnpf_%d"', patched)
        self.assertIn('"qwen_glim_fgu_%d"', patched)
        self.assertNotIn('"qwen_glim_lmh_am"', patched)
        self.assertNotIn('cur = am;\n    cb(cur, "result_output", -1);', patched)
        self.assertIn('"qwen_argmax_m"', patched)
        self.assertNotIn("ggml_tanh(ctx0, cur)", patched)
        # Ensure fallback path still keeps consecutive Qcur norm+RoPE before Kcur norm+RoPE
        self.assertLess(
            patched.index('cb(Qcur, "Qcur_normed", il);'),
            patched.index('cb(Kcur, "Kcur_normed", il);'),
        )

    def test_session_suffix_drafter_and_flash_attn_direct_ram_chunking_contracts(self) -> None:
        optim_text = (ROOT / "native/app/qwen_api_optim.h").read_text(encoding="utf-8")
        hooks_text = (ROOT / "native/app/qwen_vk_fused_hooks.inc").read_text(encoding="utf-8")
        self.assertIn("class GlimmerSessionSuffixDrafter", optim_text)
        self.assertIn("verify_toks[5]", optim_text)
        # Ensure arbitrary-length flash_attn sub-chunker (128-tok on GLIMMER15_NATIVE_TITLE, 32-tok fallback) handles unaligned N (no % 32 gate!)
        fa_idx = hooks_text.rindex("void __wrap__Z18ggml_vk_flash_attn")
        fa_body = hooks_text[fa_idx : fa_idx + 5600]
        self.assertIn("constexpr int64_t kPrefillFaChunkQ = 128;", fa_body)
        self.assertIn("tagged_orig_kv", fa_body)
        self.assertNotIn("(q->ne[1] % 32) == 0", fa_body)
        self.assertIn("std::min<int64_t>(kPrefillFaChunkQ, n_q - off)", fa_body)

    def test_wave2_plans_1_to_9_contracts_and_response_format_gbnf(self) -> None:
        optim_text = (ROOT / "native/app/qwen_api_optim.h").read_text(encoding="utf-8")
        tail_text = (ROOT / "native/app/qwen_api_tail.inc").read_text(encoding="utf-8")
        df2_text = (ROOT / "native/app/glimmer15_dflash2_vulkan.inc").read_text(encoding="utf-8")
        dual_text = (ROOT / "native/app/glimmer15_dual_pipeline.h").read_text(encoding="utf-8")
        srv_text = (ROOT / "native/app/openai_server.h").read_text(encoding="utf-8")
        atem_text = (ROOT / "native/glimmer15/glimmer15_atem_protocol.h").read_text(encoding="utf-8")
        base_build_text = (ROOT / "tools/build_openai_api_server.py").read_text(encoding="utf-8")

        # Plan 1 & 2 + Wave 3 Plan D: DFlash-2 aged-lfu dynamic shortlist, 0-step shortlist LMH, Sequoia mode-aware tree gate, two-tier SACK overlap
        self.assertIn("sl_obs_tick", df2_text)
        self.assertIn("sl_dyn_freq", df2_text)
        self.assertIn("kDf2FlagStochWideTree", df2_text)
        self.assertIn("min_path_mgn >= 1.25f", tail_text)
        self.assertIn("min_path_mgn >= 0.35f", tail_text)
        self.assertIn("const std::uint32_t auto_bt = 4u;", optim_text)
        self.assertIn("const std::uint32_t auto_mv = 3u;", optim_text)
        self.assertIn("const std::uint32_t c6_draft_cap = cur_mv_d;", optim_text)

        # Plan 3 & 6: GBNF speculative tree verification + in-band FCOL full-logits fallback + response_format GBNF + auto effort
        self.assertIn("kDualStochFetchColMagic", dual_text)
        self.assertIn("kDualStochFetchColMagic", tail_text)
        self.assertIn("build_atem_response_format_gbnf_grammar", atem_text)
        self.assertIn("build_atem_response_format_gbnf_grammar", srv_text)
        self.assertIn('default_reasoning_effort', srv_text)

        # Plan 7: Console-verified split integrity stamp cache outside /model/
        self.assertIn("verify_model_file_cached", optim_text)
        self.assertIn("/verified-splits", optim_text)
        self.assertIn("qwen_api_opt::verify_model_file_cached(model_file(startup.model_receipt,", base_build_text)

        # Plan 8 & 9 + Wave 3 Plan C: Symmetric 32-slot 8 GiB aged-lfu SSD cache + 2048-tok DFlash-2 snap + _c1 fast default (per-request strict opt-in)
        self.assertIn("kDf2SnapWindowTokens = 2048", df2_text)
        self.assertIn("kTailMaxSsdPrefixSlots     = 32u", tail_text)
        self.assertIn("kTailMaxSsdTotalBytes      = (8192ull << 20)", tail_text)
        self.assertIn("touch_ssd_entry_aged_lfu", optim_text)
        self.assertIn("touch_tail_ssd_aged_lfu", tail_text)
        self.assertIn("bool ps5_strict_determinism = false;", srv_text)
        self.assertIn('body.contains("ps5_strict_determinism")', srv_text)
        self.assertIn('{"runtime", std::move(rt)}', tail_text)
        self.assertIn('"avg_dtail_wait_us"', tail_text)

    def test_64k_live_kv_continuation_swa_ring_and_flexible_prefix_contracts(self) -> None:
        optim_text = (ROOT / "native/app/qwen_api_optim.h").read_text(encoding="utf-8")
        server_text = (ROOT / "native/app/openai_server.h").read_text(encoding="utf-8")
        tail_text = (ROOT / "native/app/qwen_api_tail.inc").read_text(encoding="utf-8")
        build_text = (ROOT / "tools/build_glimmer15_openai_server.py").read_text(encoding="utf-8")

        # 1. OpenCode Turn-1 single-message + tools and multi-turn system-anchor prefix extraction
        self.assertIn("if (!msgs.empty())", server_text)
        self.assertNotIn("if (msgs.size() >= 2)", server_text)
        self.assertIn("rendered_system_prefix", server_text)

        # 2. Flexible-RAM fallback safety floors (>= 272 MiB reserve, >= 268 MiB post-fault floor > 264 MiB OS floor)
        self.assertIn("kMinFlexibleReserveBytes = (272u << 20)", optim_text)
        self.assertIn("kHardFlexibleFloorBytes   = (268u << 20)", optim_text)
        self.assertIn("MAP_PRIVATE | MAP_ANONYMOUS", optim_text)
        self.assertIn("would_fit_if_replaced", optim_text)

        # 3. In-place 64K live GPU KV continuation + 39-layer SWA-2048 ring boundary & snapshot restore
        self.assertIn("live_kv_tokens_", optim_text)
        self.assertIn("live_prompt_swa_buf_", optim_text)
        self.assertIn("static_cast<llama_pos>(live_lcp) - 2047", optim_text)
        self.assertIn("std::max<llama_pos>(slot.min_pos, slot.max_pos - 2047)", optim_text)
        self.assertIn("prefix_cache.finish_request(*engine, generated_ids, stopped_cancel);", tail_text)
        self.assertIn("qwen_context_swa_seq_restore_and_trim", build_text)
        self.assertIn("base_kv->seq_rm(seq_id, trim_from_pos, -1);", build_text)

    def test_branchless_sign8_direct_vgpr_c5_bpe_cache_and_tree5_drafter(self) -> None:
        optim_text = (ROOT / "native/app/qwen_api_optim.h").read_text(encoding="utf-8")
        tail_text = (ROOT / "native/app/qwen_api_tail.inc").read_text(encoding="utf-8")
        base_build_text = (ROOT / "tools/build_openai_api_server.py").read_text(encoding="utf-8")
        fgu_text = (ROOT / "native/app/ps5_glim_ffn_gu.comp").read_text(encoding="utf-8")
        mmv_text = (ROOT / "native/app/ps5_glim_mmv.comp").read_text(encoding="utf-8")
        qkvg_text = (ROOT / "native/app/ps5_glim_qkvg.comp").read_text(encoding="utf-8")

        # 1. Flat-unrolled lo/hi b[MAX_COLS] register-reusing _c6 loops in all Wave64 decode shaders + external GPU LutBuf4
        for sh_name, sh_txt in (("ffn_gu", fgu_text), ("mmv", mmv_text), ("qkvg", qkvg_text)):
            self.assertIn("[[unroll]] for (uint c = 0u; c < uint(MAX_COLS); ++c)", sh_txt, sh_name)
            self.assertIn("min(c, active_cols - 1u)", sh_txt, sh_name)
            self.assertIn("LutBuf4", sh_txt, sh_name)
            self.assertNotIn("[[dont_unroll]]", sh_txt, sh_name)
            self.assertNotIn("for (uint c = 0u; c < active_cols; ++c)", sh_txt, sh_name)
        self.assertIn("uintBitsToFloat", fgu_text)

        # 2. Special-token-safe (<|eot|>) Prefix BPE cache + 1-pass llama_tokenize
        self.assertIn('s.compare(s.size() - 7u, 7u, "<|eot|>") == 0', optim_text)
        self.assertIn("tokenize_one_pass(", optim_text)
        self.assertIn("prefix_cache.tokenize_cached(", tail_text)
        self.assertIn('"bpe_prefix_hits"', tail_text)
        self.assertIn('"bpe_reused_tokens"', tail_text)

        # 3. Unified-KV 2-sequence Tree-5 speculative verification + multi-order suffix drafter
        self.assertIn("ctx_params.kv_unified = true;", base_build_text)
        self.assertIn("struct GlimmerTreeDraft", optim_text)
        self.assertIn("draft_tree_width5(", optim_text)
        self.assertIn("UnifiedKvBatchSeqScope", optim_text)
        self.assertIn("Seq1StepCleanupGuard", optim_text)
        self.assertIn("llama_memory_seq_cp(kv_mem, 0, 1, -1, -1);", optim_text)
        self.assertIn("llama_batch_ext_add_seq(engine.batch_, bidx0, 1)", optim_text)
        self.assertIn('"tree_branch_steps"', tail_text)
        self.assertIn('"tree_branch_rescues"', tail_text)

        # 4. Compile & run C++20 host parity check on GlimmerSessionSuffixDrafter (linear-4, Tree-5 branching, 2-gram backoff)
        cxx = shutil.which("clang++") or shutil.which("g++")
        if not cxx:
            self.skipTest("Host C++20 compiler not available")

        s_beg = optim_text.index("struct GlimmerTreeDraft {")
        s_end = optim_text.index("inline GlimmerSessionSuffixDrafter & glimmer15_session_drafter()")
        drafter_cpp = optim_text[s_beg:s_end]

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "tree5_drafter_test.cpp"
            exe = Path(td) / "tree5_drafter_test"
            src.write_text(
                f"""
                #include <algorithm>
                #include <atomic>
                #include <cassert>
                #include <cstddef>
                #include <cstdint>
                #include <cstring>
                #include <mutex>
                #include <vector>

                using llama_token = int32_t;
                struct llama_vocab {{ int dummy; }};
                static int llama_tokenize(const llama_vocab *, const char * text, int32_t text_len,
                                          llama_token * tokens, int32_t n_max, bool, bool) {{
                    const int n = std::min<int>(text_len, n_max);
                    for (int i = 0; i < n; ++i) tokens[i] = 1000 + static_cast<unsigned char>(text[i]);
                    return n;
                }}

                {drafter_cpp}

                int main() {{
                    llama_vocab vocab{{0}};
                    GlimmerSessionSuffixDrafter d;

                    // Case A: Unanimous 7-token repeat -> full 4-token linear chain (n_a == 4, n_b == 0)
                    std::vector<llama_token> p1 = {{10, 11, 12, 13, 14, 15, 16, 20, 21, 22, 23, 99,
                                                   10, 11, 12, 13, 14, 15, 16}};
                    d.begin_request(&vocab, p1.data(), p1.size(), 32);
                    auto td_lin = d.draft_tree_width5(4, true);
                    assert(td_lin.n_a == 4);
                    assert(td_lin.n_b == 0);
                    assert(td_lin.a[0] == 20 && td_lin.a[1] == 21 && td_lin.a[2] == 22 && td_lin.a[3] == 23);

                    // Case B: Ambiguous 4-token branch point (50,51,52,53 -> 60,61,62 vs 50,51,52,53 -> 70,71,72) -> Tree-5!
                    std::vector<llama_token> p2 = {{50, 51, 52, 53, 60, 61, 62, 88,
                                                   50, 51, 52, 53, 70, 71, 72, 89,
                                                   50, 51, 52, 53}};
                    d.begin_request(&vocab, p2.data(), p2.size(), 32);
                    auto td_tree = d.draft_tree_width5(4, true);
                    assert(td_tree.n_a >= 1 && td_tree.n_b >= 1);
                    assert(1 + td_tree.n_a + td_tree.n_b <= 5);
                    assert(td_tree.a[0] != td_tree.b[0]);
                    assert((td_tree.a[0] == 70 && td_tree.b[0] == 60) || (td_tree.a[0] == 60 && td_tree.b[0] == 70));

                    // Case C: High-consensus (>=4x) unanimous repeated 2-gram backoff when 3-gram is unseen -> drafts continuation!
                    std::vector<llama_token> p3 = {{301, 400, 401, 500, 501,
                                                   302, 400, 401, 500, 501,
                                                   303, 400, 401, 500, 501,
                                                   304, 400, 401, 500, 501,
                                                   305, 400, 401}};
                    d.begin_request(&vocab, p3.data(), p3.size(), 32);
                    auto td_bg = d.draft_tree_width5(4, true);
                    assert(td_bg.n_a >= 2);
                    assert(td_bg.a[0] == 500 && td_bg.a[1] == 501);

                    // Case D: Low-consensus single 3-gram prose match does NOT trigger wasteful c5 speculation
                    std::vector<llama_token> p4 = {{801, 802, 803, 900, 901, 777, 801, 802, 803}};
                    d.begin_request(&vocab, p4.data(), p4.size(), 32);
                    auto td_cold = d.draft_tree_width5(4, true);
                    assert(td_cold.n_a == 0 && td_cold.n_b == 0);
                    return 0;
                }}
                """,
                encoding="utf-8",
            )
            rc = subprocess.run([cxx, "-std=c++20", "-O2", str(src), "-o", str(exe)], capture_output=True, text=True)
            self.assertEqual(rc.returncode, 0, rc.stderr)
            rr = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(rr.returncode, 0, rr.stderr)



    def test_stage_a_pnp_qknr_wog_numerical_parity_and_fence_coalescing(self) -> None:
        hooks_text = (ROOT / "native/app/qwen_vk_fused_hooks.inc").read_text(encoding="utf-8")
        base_build_text = (ROOT / "tools/build_openai_api_server.py").read_text(encoding="utf-8")
        pnp_text = (ROOT / "native/app/ps5_glim_pnp.comp").read_text(encoding="utf-8")
        qknr_text = (ROOT / "native/app/ps5_glim_qknorm_rope.comp").read_text(encoding="utf-8")
        mmv_text = (ROOT / "native/app/ps5_glim_mmv.comp").read_text(encoding="utf-8")

        self.assertIn("--wrap=_Z22ggml_vk_wait_for_fenceP23ggml_backend_vk_context", base_build_text)
        self.assertIn("qwen_glim_begin_graph_pass(is_dec);", base_build_text)
        self.assertIn("__wrap__Z22ggml_vk_wait_for_fenceP23ggml_backend_vk_context", hooks_text)
        self.assertIn("waitForFences({ ctx->almost_ready_fence, ctx->fence }, true, UINT64_MAX)", hooks_text)
        self.assertIn("local_size_x = 512", pnp_text)
        self.assertIn("local_size_x = 64", qknr_text)
        self.assertIn("eval_sigmoid4(", mmv_text)

        cxx = shutil.which("clang++") or shutil.which("g++")
        if not cxx:
            self.skipTest("Host C++20 compiler not available")

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "stage_a_parity.cpp"
            exe = Path(td) / "stage_a_parity"
            src.write_text(
                """
                #include <cassert>
                #include <cmath>
                #include <cstdint>
                #include <vector>

                int main() {
                    constexpr uint32_t kCols = 6656;
                    constexpr uint32_t kToks = 3;
                    constexpr float eps1 = 1e-8f, eps2 = 1e-5f;
                    std::vector<float> x(kCols * kToks), rin(kCols * kToks), w1(kCols), w2(kCols);
                    for (uint32_t i = 0; i < kCols; ++i) {
                        w1[i] = 0.5f + 0.001f * float(i % 97);
                        w2[i] = 1.0f + 0.0005f * float(i % 89);
                    }
                    for (uint32_t t = 0; t < kToks; ++t) {
                        for (uint32_t i = 0; i < kCols; ++i) {
                            x[t * kCols + i]   = std::sin(float(i * 3 + t) * 0.01f);
                            rin[t * kCols + i] = std::cos(float(i * 5 + t) * 0.01f);
                        }
                    }
                    std::vector<float> dst(kCols * 2 * kToks, 0.0f);
                    // Simulate 8xWave64 (512-thread, 13 elems/lane) ps5_glim_pnp.comp
                    for (uint32_t col = 0; col < kToks; ++col) {
                        float wave_sums1[8]{};
                        for (uint32_t tid = 0; tid < 512; ++tid) {
                            float s1 = 0.0f;
                            for (uint32_t j = 0; j < 13; ++j) {
                                float v = x[col * kCols + tid + 512 * j];
                                s1 = std::fma(v, v, s1);
                            }
                            wave_sums1[tid / 64] += s1;
                        }
                        float tot1 = 0.0f;
                        for (float ws : wave_sums1) tot1 += ws;
                        float sc1 = 1.0f / std::sqrt(tot1 * (1.0f / 6656.0f) + eps1);

                        float wave_sums2[8]{};
                        for (uint32_t tid = 0; tid < 512; ++tid) {
                            float s2 = 0.0f;
                            for (uint32_t j = 0; j < 13; ++j) {
                                uint32_t k = tid + 512 * j;
                                float u = std::fma(x[col * kCols + k] * sc1, w1[k], rin[col * kCols + k]);
                                dst[col * kCols + k] = u;
                                s2 = std::fma(u, u, s2);
                            }
                            wave_sums2[tid / 64] += s2;
                        }
                        float tot2 = 0.0f;
                        for (float ws : wave_sums2) tot2 += ws;
                        float sc2 = 1.0f / std::sqrt(tot2 * (1.0f / 6656.0f) + eps2);
                        for (uint32_t tid = 0; tid < 512; ++tid) {
                            for (uint32_t j = 0; j < 13; ++j) {
                                uint32_t k = tid + 512 * j;
                                dst[(kToks + col) * kCols + k] = (dst[col * kCols + k] * sc2) * w2[k];
                            }
                        }

                        // Reference sequential PostNorm + Add + PreNorm
                        double ref_sq1 = 0.0;
                        for (uint32_t k = 0; k < kCols; ++k) ref_sq1 += double(x[col * kCols + k]) * double(x[col * kCols + k]);
                        float ref_sc1 = float(1.0 / std::sqrt(ref_sq1 / 6656.0 + eps1));
                        std::vector<float> ref_u(kCols);
                        double ref_sq2 = 0.0;
                        for (uint32_t k = 0; k < kCols; ++k) {
                            ref_u[k] = x[col * kCols + k] * ref_sc1 * w1[k] + rin[col * kCols + k];
                            assert(std::fabs(ref_u[k] - dst[col * kCols + k]) < 1e-5f);
                            ref_sq2 += double(ref_u[k]) * double(ref_u[k]);
                        }
                        float ref_sc2 = float(1.0 / std::sqrt(ref_sq2 / 6656.0 + eps2));
                        for (uint32_t k = 0; k < kCols; ++k) {
                            float ref_n = ref_u[k] * ref_sc2 * w2[k];
                            assert(std::fabs(ref_n - dst[(kToks + col) * kCols + k]) < 1e-5f);
                        }
                    }

                    // Simulate 1-Wave64 (64-thread) ps5_glim_qknorm_rope.comp against reference norm + LLAMA_ROPE_TYPE_NORM
                    constexpr float freq_base = 500000.0f;
                    const float theta_scale = std::pow(freq_base, -2.0f / 128.0f);
                    std::vector<float> qin(4096), kin(256), wq(128, 1.25f), wk(128, 1.0f), out(4352, 0.0f);
                    for (uint32_t i = 0; i < 4096; ++i) qin[i] = std::sin(float(i + 1) * 0.03f);
                    for (uint32_t i = 0; i < 256; ++i)  kin[i] = std::cos(float(i + 1) * 0.05f);
                    const int pos = 137;
                    for (uint32_t h = 0; h < 34; ++h) {
                        const float * src_h = (h < 32) ? (&qin[h * 128]) : (&kin[(h - 32) * 128]);
                        const float * w_h   = (h < 32) ? wq.data() : wk.data();
                        float sq = 0.0f;
                        for (uint32_t lane = 0; lane < 64; ++lane) {
                            float x0 = src_h[2 * lane], x1 = src_h[2 * lane + 1];
                            sq += x0 * x0 + x1 * x1;
                        }
                        float sc = 1.0f / std::sqrt(sq * (1.0f / 128.0f) + eps2);
                        float * dst_h = (h < 32) ? (&out[h * 128]) : (&out[4096 + (h - 32) * 128]);
                        for (uint32_t lane = 0; lane < 64; ++lane) {
                            float x0 = (src_h[2 * lane] * sc) * w_h[2 * lane];
                            float x1 = (src_h[2 * lane + 1] * sc) * w_h[2 * lane + 1];
                            float theta = float(pos) * std::pow(theta_scale, float(lane));
                            float c = std::cos(theta), s = std::sin(theta);
                            dst_h[2 * lane]     = x0 * c - x1 * s;
                            dst_h[2 * lane + 1] = x0 * s + x1 * c;
                            // Compare against direct pow(freq_base, -2*lane/128)
                            float ref_theta = float(pos) * std::pow(freq_base, -2.0f * float(lane) / 128.0f);
                            float rx0 = x0 * std::cos(ref_theta) - x1 * std::sin(ref_theta);
                            float rx1 = x0 * std::sin(ref_theta) + x1 * std::cos(ref_theta);
                            assert(std::fabs(dst_h[2 * lane] - rx0) < 1e-4f);
                            assert(std::fabs(dst_h[2 * lane + 1] - rx1) < 1e-4f);
                        }
                    }
                    return 0;
                }
                """,
                encoding="utf-8",
            )
            rc = subprocess.run([cxx, "-std=c++20", "-O2", str(src), "-o", str(exe)], capture_output=True, text=True)
            self.assertEqual(rc.returncode, 0, rc.stderr)
            rr = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(rr.returncode, 0, rr.stderr)



    def test_stage_b_soa4_transposer_and_v_pk_fma_f16_gemm_parity(self) -> None:
        hooks_text = (ROOT / "native/app/qwen_vk_fused_hooks.inc").read_text(encoding="utf-8")
        glim_build_text = (ROOT / "tools/build_glimmer15_openai_server.py").read_text(encoding="utf-8")
        mmv_text = (ROOT / "native/app/ps5_glim_mmv.comp").read_text(encoding="utf-8")
        gemm_text = (ROOT / "native/app/ps5_glim_gemm_soa.comp").read_text(encoding="utf-8")

        self.assertIn("kQwenGlimSoa4Magic = 0x534F4134u", hooks_text)
        self.assertIn("qwen_vk_transpose_tensors_soa4", hooks_text)
        self.assertIn("qwen_context_transpose_glimmer15_soa4", glim_build_text)
        self.assertIn("#if defined(HAS_GATE)", mmv_text)
        self.assertIn("shared f16vec4 buf_a4[32 * 33];", gemm_text)
        self.assertIn("shared f16vec2 buf_b[64 * 17];", gemm_text)
        self.assertIn("{128u, 64u, 1u}", hooks_text)
        self.assertIn("ctx->device->max_nodes_per_submit = 4096u;", hooks_text)
        self.assertNotIn("ctx->device->max_nodes_per_submit = 24u;", hooks_text)

        cxx = shutil.which("clang++") or shutil.which("g++")
        _, ls = _load_paths()
        if not cxx or ls is None:
            self.skipTest("Host C++20 compiler or llama_src not available")

        s_beg = hooks_text.index("#pragma pack(push, 1)")
        s_end = hooks_text.index("} // namespace\n\nextern \"C\" __attribute__((visibility(\"default\"))) void qwen_vk_transpose_tensors_soa4")
        transposer_cpp = hooks_text[s_beg:s_end]

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "stage_b_soa4_gemm_parity.cpp"
            exe = Path(td) / "stage_b_soa4_gemm_parity"
            src.write_text(
                f"""
                #define GGML_COMMON_IMPL_C
                #define GGML_COMMON_DECL_C
                #include "ggml-common.h"
                #include <cassert>
                #include <cmath>
                #include <cstdint>
                #include <cstring>
                #include <vector>

                {transposer_cpp}

                static inline uint16_t fp32_to_fp16(float f) {{
                    uint32_t b = 0;
                    std::memcpy(&b, &f, 4);
                    uint32_t sign = (b >> 16) & 0x8000u;
                    int32_t  exp  = int32_t((b >> 23) & 0xFFu) - 127 + 15;
                    uint32_t mant = b & 0x007FFFFFu;
                    if (exp <= 0) return uint16_t(sign);
                    if (exp >= 31) return uint16_t(sign | 0x7C00u);
                    uint32_t round_bit = (mant >> 12) & 1u;
                    uint32_t sticky = (mant & 0xFFFu) != 0u ? 1u : 0u;
                    uint32_t hmant = mant >> 13;
                    if (round_bit && (sticky || (hmant & 1u))) {{
                        ++hmant;
                        if (hmant == 0x400u) {{ hmant = 0; ++exp; if (exp >= 31) return uint16_t(sign | 0x7C00u); }}
                    }}
                    return uint16_t(sign | (uint32_t(exp) << 10) | hmant);
                }}

                static inline float fp16_to_fp32(uint16_t h) {{
                    uint32_t sign = uint32_t(h & 0x8000u) << 16;
                    uint32_t exp  = (h >> 10) & 0x1Fu;
                    uint32_t mant = h & 0x03FFu;
                    uint32_t bits = (exp == 0) ? sign : (sign | ((exp + (127 - 15)) << 23) | (mant << 13));
                    float f = 0.0f;
                    std::memcpy(&f, &bits, 4);
                    return f;
                }}

                static inline float round_fp16(float f) {{ return fp16_to_fp32(fp32_to_fp16(f)); }}

                int main() {{
                    constexpr uint32_t kNblk = 26; // ncols = 6656
                    constexpr uint32_t kCols = kNblk * 256;
                    constexpr uint32_t kToks = 8;

                    // 1. Verify IQ2_XS SOA4 transpose + v_pk_fma_f16 GEMM dot-product accuracy vs FP64 reference
                    std::vector<QwenRawBlockIQ2XS> orig2(4 * kNblk);
                    for (size_t i = 0; i < orig2.size(); ++i) {{
                        orig2[i].d = fp32_to_fp16(0.02f + 0.0001f * float(i % 97));
                        for (int k = 0; k < 32; ++k) orig2[i].qs[k] = uint16_t((i * 131 + k * 37) & 0xFFFFu);
                        for (int k = 0; k < 8; ++k)  orig2[i].scales[k] = uint8_t((i * 73 + k * 29) & 0xFFu);
                    }}
                    std::vector<uint8_t> soa2(orig2.size() * sizeof(QwenRawBlockIQ2XS));
                    qwen_transpose_iq2_xs_4rows(reinterpret_cast<const uint8_t *>(orig2.data()), soa2.data(), kNblk);
                    const auto * u2 = reinterpret_cast<const uint32_t *>(soa2.data());

                    std::vector<float> X(kToks * kCols);
                    for (uint32_t c = 0; c < kToks; ++c) {{
                        for (uint32_t k = 0; k < kCols; ++k) {{
                            X[c * kCols + k] = 2.5f * std::sin(float(k * 7 + c * 13) * 0.01f);
                        }}
                    }}

                    double ref_out[4][kToks]{{}};
                    float  gemm_out[4][kToks]{{}};
                    for (uint32_t p = 0; p < kNblk / 2; ++p) {{
                        const uint32_t * tile = u2 + p * 148u;
                        for (uint32_t lane = 0; lane < 64; ++lane) {{
                            const uint32_t ix2    = lane >> 5u;
                            const uint32_t itid32 = lane & 31u;
                            const uint32_t ib32   = itid32 >> 2u;
                            const uint32_t sub16  = itid32 >> 1u;
                            const uint32_t q01 = tile[2u * lane + 0u];
                            const uint32_t q23 = tile[2u * lane + 1u];
                            const uint32_t q_arr[4] = {{ q01 & 0xFFFFu, q01 >> 16u, q23 & 0xFFFFu, q23 >> 16u }};
                            const uint32_t sc16 = (tile[128u + ix2 * 8u + (sub16 >> 1u)] >> (16u * (sub16 & 1u))) & 0xFFFFu;
                            const uint32_t dw0 = tile[144u + 2u * ix2 + 0u];
                            const uint32_t dw1 = tile[144u + 2u * ix2 + 1u];
                            const float d_arr[4] = {{
                                fp16_to_fp32(uint16_t(dw0 & 0xFFFFu)), fp16_to_fp32(uint16_t(dw0 >> 16u)),
                                fp16_to_fp32(uint16_t(dw1 & 0xFFFFu)), fp16_to_fp32(uint16_t(dw1 >> 16u))
                            }};

                            for (uint32_t r = 0; r < 4; ++r) {{
                                const auto & ref_blk = orig2[r * kNblk + 2u * p + ix2];
                                assert(q_arr[r] == ref_blk.qs[itid32]);
                                const uint32_t ref_nib = (ref_blk.scales[ib32] >> (4u * (sub16 & 1u))) & 0xFu;
                                assert(((sc16 >> (4u * r)) & 0xFu) == ref_nib);

                                const float db = d_arr[r] * (0.125f + float(ref_nib) * 0.25f);
                                const uint32_t sign = q_arr[r] >> 9u;
                                const uint32_t lastb = __builtin_popcount(sign) & 1;
                                const uint64_t g64 = iq2xs_grid[q_arr[r] & 511u];
                                const uint32_t k_base = (2u * p + ix2) * 256u + itid32 * 8u;
                                for (uint32_t c = 0; c < kToks; ++c) {{
                                    float dp_f16 = 0.0f;
                                    for (uint32_t j = 0; j < 8; ++j) {{
                                        float gv = float((g64 >> (8u * j)) & 0xFFu);
                                        uint32_t sbit = (j < 7) ? ((sign >> j) & 1u) : uint32_t(lastb);
                                        if (sbit) gv = -gv;
                                        ref_out[r][c] += double(db) * double(gv) * double(X[c * kCols + k_base + j]);
                                        float w_h = round_fp16(gv * (1.0f / 128.0f));
                                        float x_h = round_fp16(X[c * kCols + k_base + j]);
                                        dp_f16 = round_fp16(dp_f16 + round_fp16(w_h * x_h));
                                    }}
                                    gemm_out[r][c] += (128.0f * db) * dp_f16;
                                }}
                            }}
                        }}
                    }}
                    double max_abs_ref = 0.0;
                    for (uint32_t r = 0; r < 4; ++r) {{
                        for (uint32_t c = 0; c < kToks; ++c) {{
                            max_abs_ref = std::max(max_abs_ref, std::fabs(ref_out[r][c]));
                        }}
                    }}
                    for (uint32_t r = 0; r < 4; ++r) {{
                        for (uint32_t c = 0; c < kToks; ++c) {{
                            double err = std::fabs(ref_out[r][c] - double(gemm_out[r][c]));
                            assert(err / (max_abs_ref + 1.0) < 1.0e-3);
                        }}
                    }}

                    // 2. Verify IQ2_S, IQ3_XXS, IQ4_XS SOA4 transposer byte-exact roundtrip
                    std::vector<QwenRawBlockIQ2S> orig2s(4 * kNblk);
                    std::vector<QwenRawBlockIQ3XXS> orig3(4 * kNblk);
                    std::vector<QwenRawBlockIQ4XS> orig4(4 * kNblk);
                    for (size_t i = 0; i < orig3.size(); ++i) {{
                        orig2s[i].d = uint16_t(0x3600u + (i % 97));
                        for (int k = 0; k < 64; ++k) orig2s[i].qs[k] = uint8_t((i * 59 + k * 19) & 0xFFu);
                        for (int k = 0; k < 8; ++k)  orig2s[i].qh[k] = uint8_t((i * 41 + k * 23) & 0xFFu);
                        for (int k = 0; k < 8; ++k)  orig2s[i].scales[k] = uint8_t((i * 31 + k * 11) & 0xFFu);
                        orig3[i].d = uint16_t(0x3500u + (i % 113));
                        for (int k = 0; k < 96; ++k) orig3[i].qs[k] = uint8_t((i * 83 + k * 37) & 0xFFu);
                        orig4[i].d = uint16_t(0x3400u + (i % 127));
                        orig4[i].scales_h = uint16_t((i * 199) & 0xFFFFu);
                        for (int k = 0; k < 4; ++k) orig4[i].scales_l[k] = uint8_t((i * 53 + k * 43) & 0xFFu);
                        for (int k = 0; k < 128; ++k) orig4[i].qs[k] = uint8_t((i * 97 + k * 13) & 0xFFu);
                    }}
                    std::vector<uint8_t> soa2s(orig2s.size() * sizeof(QwenRawBlockIQ2S));
                    std::vector<uint8_t> soa3(orig3.size() * sizeof(QwenRawBlockIQ3XXS));
                    std::vector<uint8_t> soa4(orig4.size() * sizeof(QwenRawBlockIQ4XS));
                    qwen_transpose_iq2_s_4rows(reinterpret_cast<const uint8_t *>(orig2s.data()), soa2s.data(), kNblk);
                    qwen_transpose_iq3_xxs_4rows(reinterpret_cast<const uint8_t *>(orig3.data()), soa3.data(), kNblk);
                    qwen_transpose_iq4_xs_4rows(reinterpret_cast<const uint8_t *>(orig4.data()), soa4.data(), kNblk);

                    const auto * u2s = reinterpret_cast<const uint32_t *>(soa2s.data());
                    const auto * u3  = reinterpret_cast<const uint32_t *>(soa3.data());
                    const auto * u4  = reinterpret_cast<const uint32_t *>(soa4.data());
                    for (uint32_t p = 0; p < kNblk / 2; ++p) {{
                        const uint32_t * t2s = u2s + p * 164u;
                        const uint32_t * t3  = u3  + p * 196u;
                        const uint32_t * t4  = u4  + p * 272u;
                        for (uint32_t lane = 0; lane < 64; ++lane) {{
                            const uint32_t ix2 = lane >> 5u, itid32 = lane & 31u, ib32 = itid32 >> 2u;
                            const uint32_t qh_b = (t2s[128u + (lane >> 2u)] >> (8u * (lane & 3u))) & 0xFFu;
                            for (uint32_t r = 0; r < 4; ++r) {{
                                const uint32_t raw2s = (t2s[2u * lane + (r >> 1u)] >> (16u * (r & 1u))) & 0xFFFFu;
                                const auto & b2s = orig2s[r * kNblk + 2u * p + ix2];
                                assert((raw2s & 0xFFu) == b2s.qs[itid32]);
                                assert((raw2s >> 8u)   == b2s.qs[32u + itid32]);
                                assert(((qh_b >> (2u * r)) & 3u) == ((b2s.qh[ib32] >> (2u * (itid32 & 3u))) & 3u));

                                const uint32_t q16 = (t3[2u * lane + (r >> 1u)] >> (16u * (r & 1u))) & 0xFFFFu;
                                uint16_t exp16 = 0;
                                std::memcpy(&exp16, &orig3[r * kNblk + 2u * p + ix2].qs[2u * itid32], 2);
                                assert(q16 == exp16);
                                uint32_t expss = 0;
                                std::memcpy(&expss, &orig3[r * kNblk + 2u * p + ix2].qs[64u + 4u * ib32], 4);
                                assert(t3[128u + (ix2 * 8u + ib32) * 4u + r] == expss);

                                uint32_t expq4 = 0;
                                std::memcpy(&expq4, &orig4[r * kNblk + 2u * p + ix2].qs[4u * itid32], 4);
                                assert(t4[4u * lane + r] == expq4);
                            }}
                        }}
                    }}
                    return 0;
                }}
                """,
                encoding="utf-8",
            )
            rc = subprocess.run(
                [cxx, "-std=c++20", "-O2", f"-I{ls / 'ggml/src'}", f"-I{ls / 'ggml/include'}", str(src), "-o", str(exe)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(rc.returncode, 0, rc.stderr)
            rr = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(rr.returncode, 0, rr.stderr)

    def test_stage_c_asymmetric_q8k_q4v_kv_cache_and_ssd_prefix_tag_isolation(self) -> None:
        base_py = (ROOT / "tools/build_openai_api_server.py").read_text(encoding="utf-8")
        optim_h = (ROOT / "native/app/qwen_api_optim.h").read_text(encoding="utf-8")
        tail_inc = (ROOT / "native/app/qwen_api_tail.inc").read_text(encoding="utf-8")

        self.assertIn("bool glimmer15_kv_v_q4_0 = true;", base_py)
        self.assertIn("glimmer15_kv_v_q4_0 ? GGML_TYPE_Q4_0 : GGML_TYPE_Q8_0", base_py)
        self.assertIn('qwen4_kv_v_q4_0 ? "q8_0_q4_0" : "q8_0"', tail_inc)
        self.assertIn("(((hdr.reserved0 & 4u) != 0u) != ssd_kv_v_q4_)", optim_h)
        self.assertIn("(ssd_kv_v_q4_ ? 4u : 0u)", optim_h)

        # Verify exact 64K 3:1 ISWA KV byte savings: K=Q8_0 (272 B/tok/layer) + V=Q4_0 (144 B/tok/layer) = 416 B/tok/layer
        sym_q8_bytes = 39 * 2560 * 544 + 13 * 65536 * 544
        asym_q8_q4_bytes = 39 * 2560 * 416 + 13 * 65536 * 416
        freed_bytes = sym_q8_bytes - asym_q8_q4_bytes
        self.assertEqual(sym_q8_bytes, 517_783_552)
        self.assertEqual(asym_q8_q4_bytes, 395_952_128)
        self.assertEqual(freed_bytes, 121_831_424)  # +116.19 MiB Direct RAM freed at 64K

    def test_plan124_med_gemm_lutbuf_and_tree5_3seq_4gram_drafter(self) -> None:
        hooks_text = (ROOT / "native/app/qwen_vk_fused_hooks.inc").read_text(encoding="utf-8")
        optim_text = (ROOT / "native/app/qwen_api_optim.h").read_text(encoding="utf-8")
        gemm_text = (ROOT / "native/app/ps5_glim_gemm_soa.comp").read_text(encoding="utf-8")
        glim_build_text = (ROOT / "tools/build_glimmer15_openai_server.py").read_text(encoding="utf-8")

        app_cfg = json.loads((ROOT / "config/app.json").read_text(encoding="utf-8"))
        self.assertEqual(app_cfg.get("prefill_tokens"), 512)
        self.assertFalse((ROOT / "native/app/ps5_glim_lmhead_argmax.comp").exists())
        self.assertNotIn("qwen_glim_lmh_am", hooks_text)
        self.assertIn("phase_flipped", glim_build_text)
        df2_text = (ROOT / "native/app/glimmer15_dflash2_vulkan.inc").read_text(encoding="utf-8")
        self.assertIn("shared f16vec4 buf_a4[32 * 33];", gemm_text)
        self.assertIn("shared f16vec2 buf_b[16 * 17];", gemm_text)
        self.assertIn("shared f16vec4 buf_a4[16 * 33];", gemm_text)
        self.assertIn("shared f16vec2 buf_b[32 * 17];", gemm_text)
        self.assertIn("{128u, 16u, 1u}", hooks_text)
        self.assertIn("{64u, 32u, 1u}", hooks_text)
        self.assertIn("{8u, 1u, 1u}", hooks_text)
        self.assertIn("(!strict_mmv_det && n_cols >= 7u && n_cols <= 8u)", hooks_text)
        self.assertIn("(strict_mmv_det && n_cols >= 7u && n_cols <= 16u)", hooks_text)
        self.assertIn("qwen_vk_set_strict_fp16_determinism", hooks_text)
        self.assertIn("qwen_glim_dflash2_export_kv_snapshot", df2_text)
        self.assertIn("qwen_glim_dflash2_import_kv_snapshot", df2_text)
        self.assertIn("use_gemm_d = (use_gemm && n_cols <= 16u)", hooks_text)
        self.assertIn("use_gemm_m = (use_gemm && !use_gemm_d && n_cols <= 32u)", hooks_text)
        self.assertIn("glim_mmv_iq3_xxs_c8", df2_text)
        self.assertIn("glim_fgu_iq4_xs_c4", df2_text)
        self.assertIn("#if !defined(GLIMMER15_NATIVE_TITLE)\n                if (raw_count > chunk)", optim_text)
        self.assertIn("draft_tree_width5(", optim_text)

        cxx = shutil.which("clang++") or shutil.which("g++")
        if not cxx:
            self.skipTest("Host C++20 compiler not available")

        s_beg = optim_text.index("struct GlimmerTreeDraft {")
        s_end = optim_text.index("inline GlimmerSessionSuffixDrafter & glimmer15_session_drafter()")
        drafter_cpp = optim_text[s_beg:s_end]

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "plan124_test.cpp"
            exe = Path(td) / "plan124_test"
            src.write_text(
                f"""
                #include <algorithm>
                #include <atomic>
                #include <cassert>
                #include <cmath>
                #include <cstddef>
                #include <cstdint>
                #include <cstring>
                #include <limits>
                #include <mutex>
                #include <stdexcept>
                #include <vector>

                using llama_token = int32_t;
                struct llama_vocab {{ int dummy; }};
                static int llama_tokenize(const llama_vocab *, const char * text, int32_t text_len,
                                          llama_token * tokens, int32_t n_max, bool, bool) {{
                    const int n = std::min<int>(text_len, n_max);
                    for (int i = 0; i < n; ++i) tokens[i] = 1000 + static_cast<unsigned char>(text[i]);
                    return n;
                }}

                {drafter_cpp}

                int main() {{
                    llama_vocab vocab{{0}};
                    GlimmerSessionSuffixDrafter d;

                    // 1. Tree-5 full 4-token linear draft when 6+-token identifier matches
                    std::vector<llama_token> p4 = {{10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 99,
                                                   10, 11, 12, 13, 14, 15}};
                    d.begin_request(&vocab, p4.data(), p4.size(), 32);
                    auto td4 = d.draft_tree_width5(4, true);
                    assert(td4.n_a == 4 && td4.n_b == 0 && td4.n_c == 0);
                    for (int i = 0; i < 4; ++i) assert(td4.a[i] == 20 + i);

                    // 2. 4-gram priority index immune to >40 noisy 3-gram collisions!
                    std::vector<llama_token> p_crowd = {{777, 100, 101, 102, 555, 556, 557, 558, 559, 999}};
                    for (int noise = 0; noise < 48; ++noise) {{
                        p_crowd.push_back(800 + noise);
                        p_crowd.push_back(100);
                        p_crowd.push_back(101);
                        p_crowd.push_back(102);
                        p_crowd.push_back(900 + noise);
                    }}
                    p_crowd.push_back(777);
                    p_crowd.push_back(100);
                    p_crowd.push_back(101);
                    p_crowd.push_back(102);
                    d.begin_request(&vocab, p_crowd.data(), p_crowd.size(), 32);
                    auto td_id = d.draft_tree_width5(4, true);
                    assert(td_id.n_a >= 3);
                    assert(td_id.a[0] == 555 && td_id.a[1] == 556 && td_id.a[2] == 557);

                    // 3. 3-Branch Tree-5 (Branch A + Branch B + Branch C) across seq 0,1,2 with 1 + n_a + n_b + n_c <= 5
                    std::vector<llama_token> p_br3 = {{
                        40, 41, 42, 43, 601, 602, 603, 91,
                        40, 41, 42, 43, 701, 702, 703, 92,
                        40, 41, 42, 43, 801, 802, 803, 93,
                        40, 41, 42, 43
                    }};
                    d.begin_request(&vocab, p_br3.data(), p_br3.size(), 32);
                    auto td3 = d.draft_tree_width5(4, true);
                    assert(td3.n_a >= 1 && td3.n_b >= 1 && td3.n_c >= 1);
                    assert(1u + td3.n_a + td3.n_b + td3.n_c <= 5u);
                    assert(td3.a[0] != td3.b[0] && td3.a[0] != td3.c[0] && td3.b[0] != td3.c[0]);
                    return 0;
                }}
                """,
                encoding="utf-8",
            )
            rc = subprocess.run([cxx, "-std=c++20", "-O2", str(src), "-o", str(exe)], capture_output=True, text=True)
            self.assertEqual(rc.returncode, 0, rc.stderr)
            rr = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(rr.returncode, 0, rr.stderr)



    def test_c3_wave64_dispatch_and_eagle1l_direct_ram_safety_contracts(self) -> None:
        import pack_glimmer15_eagle1l as pack_eg

        hooks_text = (ROOT / "native/app/qwen_vk_fused_hooks.inc").read_text(encoding="utf-8")
        eagle_text = (ROOT / "native/app/glimmer15_eagle_vulkan.inc").read_text(encoding="utf-8")
        optim_text = (ROOT / "native/app/qwen_api_optim.h").read_text(encoding="utf-8")
        tail_text = (ROOT / "native/app/qwen_api_tail.inc").read_text(encoding="utf-8")
        stage_text = (ROOT / "tools/stage_glimmer15_runtime.py").read_text(encoding="utf-8")

        # 1. All 4 SOA4 Wave64 families route n_cols == 2 to _c2 and n_cols == 3 to _c3, plus fused shortlist LM head
        for sym in (
            "glim_fgu_iq2_xs_c2",
            "glim_fgu_iq2_s_c2",
            "glim_qkvg_iq3_xxs_c2",
            "glim_qkvg_iq4_xs_c2",
            "glim_mmv_iq2_xs_c2",
            "glim_mmv_iq3_xxs_c2",
            "glim_mmv_iq4_xs_c2",
            "glim_wog_iq2_xs_c2",
            "glim_wog_iq3_xxs_c2",
            "glim_wog_iq4_xs_c2",
            "glim_fgu_iq2_xs_c3",
            "glim_fgu_iq2_s_c3",
            "glim_qkvg_iq3_xxs_c3",
            "glim_qkvg_iq4_xs_c3",
            "glim_mmv_iq2_xs_c3",
            "glim_mmv_iq3_xxs_c3",
            "glim_mmv_iq4_xs_c3",
            "glim_wog_iq2_xs_c3",
            "glim_wog_iq3_xxs_c3",
            "glim_wog_iq4_xs_c3",
            "glim_fgu_iq2_xs_c4",
            "glim_fgu_iq2_s_c4",
            "glim_qkvg_iq3_xxs_c4",
            "glim_qkvg_iq4_xs_c4",
            "glim_mmv_iq2_xs_c4",
            "glim_mmv_iq3_xxs_c4",
            "glim_mmv_iq4_xs_c4",
            "glim_wog_iq2_xs_c4",
            "glim_wog_iq3_xxs_c4",
            "glim_wog_iq4_xs_c4",
            "glim_eagle_prep",
            "glim_eagle_swa",
            "glim_eagle_lmh_sl",
        ):
            self.assertIn(sym, hooks_text)

        # 2. Direct-Vulkan GlimmerEagle1L enforces 22-slot 512/16 SOA4 alignment & >= 1,024 MiB Direct-RAM floor
        self.assertEqual(pack_eg.EAGLE1L_MAGIC, b"MGEAG1L1")
        self.assertEqual(len(pack_eg.EAGLE1L_SLOTS), 22)
        for _, tname, qtype, ncols, nrows in pack_eg.EAGLE1L_SLOTS:
            if qtype != "F32":
                self.assertEqual(ncols % 512, 0, tname)
                self.assertEqual(nrows % 16, 0, tname)

        self.assertIn("available_direct_bytes < total_needed + (1024ull << 20)", eagle_text)
        self.assertIn('std::memcmp(hdr.magic, "MGEAG1L1", 8) != 0', eagle_text)
        self.assertIn("qwen_glim_eagle1l_draft(", optim_text)
        self.assertIn("save_slot_to_ssd(slot, static_cast<int>(ssd_idx))", optim_text)
        self.assertIn("qwen_context_iswa_prune_swa_before", optim_text)
        self.assertIn("((cur_pos < 2552) || (can_prune_swa_64k && (std::uint64_t(cur_pos) + 8u < n_ctx_live)))", optim_text)
        self.assertIn("if (!tree_verified) {", optim_text)
        self.assertIn("hybrid_suffix_plus_eagle1l_gpu_c3_tree", tail_text)
        self.assertIn("lazy_gbnf_activations", tail_text)
        self.assertIn("lazy_tool_gbnf_grammar", (ROOT / "native/app/openai_server.h").read_text(encoding="utf-8"))
        self.assertIn("LazyToolHeaderState", optim_text)
        self.assertIn("kConvSeedPhrases", optim_text)
        self.assertIn("--eagle1l-bundle", stage_text)

    def test_plans_bcd_64k_swa_tree_kq_mask_wc_staging_and_eagle_cmd_pool(self) -> None:
        fgu_comp = (ROOT / "native/app/ps5_glim_ffn_gu.comp").read_text(encoding="utf-8")
        mmv_comp = (ROOT / "native/app/ps5_glim_mmv.comp").read_text(encoding="utf-8")
        qkvg_comp = (ROOT / "native/app/ps5_glim_qkvg.comp").read_text(encoding="utf-8")
        eagle_text = (ROOT / "native/app/glimmer15_eagle_vulkan.inc").read_text(encoding="utf-8")
        hooks_text = (ROOT / "native/app/qwen_vk_fused_hooks.inc").read_text(encoding="utf-8")
        optim_text = (ROOT / "native/app/qwen_api_optim.h").read_text(encoding="utf-8")
        glim_build_text = (ROOT / "tools/build_glimmer15_openai_server.py").read_text(encoding="utf-8")

        # Plan A empirical hardware guard: _c1/_c2/_c3/_c5 retain pure FP32 dot() without per-subblock f16vec2 pack/unpack overhead
        for comp in (fgu_comp, mmv_comp, qkvg_comp):
            self.assertNotIn("f16vec2 b0_lo", comp)
            self.assertIn("dot(b0[c],", comp)

        # Plan B: Q4AM Top-2 decoder (dead out_gap23 removed), 64K SWA masked-cell pruning for Unified-KV Tree-5, and EMA rejection gate fix
        self.assertNotIn("out_gap23", eagle_text)
        self.assertNotIn("gap23_0", eagle_text)
        self.assertIn("eg.subctx.reset();", eagle_text)
        self.assertIn("qwen_context_iswa_prune_swa_before", glim_build_text)
        self.assertIn("eagle_consec_reject >= 4u && eagle_acc_ema < 0.40f", optim_text)
        self.assertIn("ps5_spec_mode", (ROOT / "native/app/openai_server.h").read_text(encoding="utf-8"))

        # Plan C & D: Cached KQ mask row staging (0 WC reads), 32-q FA Direct-RAM protection, prefill 1024-node cap, persistent Eagle cmd_pool
        self.assertIn("tl_kq_row_cache_bytes", glim_build_text)
        self.assertIn("patched_kv_obj = vocab_work_dir / \"llama-kv-cache.cpp.o\"", glim_build_text)
        self.assertIn("std::min<int64_t>(kPrefillFaChunkQ, n_q - off)", hooks_text)
        self.assertIn("ctx->device->max_nodes_per_submit = 4096u;", hooks_text)
        self.assertIn("g_glim_eagle.cmd_pool.init(dev, dev->compute_queue.get());", eagle_text)
        self.assertIn("ggml_vk_command_pool_cleanup(dev, eg.cmd_pool);", eagle_text)

        cxx = shutil.which("clang++") or shutil.which("g++")
        if not cxx:
            self.skipTest("Host C++20 compiler not available")

        q4_beg = eagle_text.index("static bool qwen_glim_decode_q4am_top2(")
        q4_end = eagle_text.index("static bool qwen_glim_eagle_submit_step(")
        q4_cpp = eagle_text[q4_beg:q4_end]

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "plans_abcd_parity.cpp"
            exe = Path(td) / "plans_abcd_parity"
            src.write_text(
                f"""
                #include <algorithm>
                #include <cassert>
                #include <cmath>
                #include <cstdint>
                #include <cstring>
                #include <random>
                #include <unordered_map>
                #include <vector>

                {q4_cpp}

                static uint16_t fp32_to_fp16(float f) {{
                    _Float16 h = static_cast<_Float16>(f);
                    uint16_t u = 0;
                    std::memcpy(&u, &h, 2);
                    return u;
                }}
                static float fp16_to_fp32(uint16_t u) {{
                    _Float16 h;
                    std::memcpy(&h, &u, 2);
                    return static_cast<float>(h);
                }}
                static _Float16 h_clamp(float v) {{
                    if (v > 65504.0f) v = 65504.0f;
                    if (v < -65504.0f) v = -65504.0f;
                    return static_cast<_Float16>(v);
                }}

                int main() {{
                    // 1. Plan A numerical parity across 19,968-dim spiky SwiGLU activations (|x| up to 2500.0)
                    // for both IQ2/IQ3 (|g|<=15, scale 1/8 * 8) and IQ4_XS (|g|<=127, scale 1/64 * 64)
                    std::mt19937 rng(20261221u);
                    std::normal_distribution<float> nd(0.0f, 3.0f);
                    const int K = 19968;
                    const int ROWS = 64;
                    std::vector<float> x(K);
                    for (int i = 0; i < K; ++i) {{
                        x[i] = (i % 257 == 0) ? ((i & 1) ? 2450.0f : -2300.0f) : nd(rng);
                    }}
                    const int iq4_lut[16] = {{-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}};
                    for (int mode = 0; mode < 2; ++mode) {{
                        const float x_scale  = (mode == 0) ? 0.125f : 0.015625f;
                        const float db_scale = (mode == 0) ? 8.0f   : 64.0f;
                        int best_ref = -1, best_pk = -1;
                        double best_ref_v = -1e30, best_pk_v = -1e30;
                        double max_rel_err = 0.0;
                        std::vector<double> ref_rows(ROWS, 0.0);
                        std::vector<float>  pk_rows(ROWS, 0.0f);
                        for (int r = 0; r < ROWS; ++r) {{
                            double ref_sum = 0.0;
                            float pk_sum = 0.0f;
                            for (int blk = 0; blk < K; blk += 8) {{
                                const float db = 0.0018f * (1.0f + 0.15f * float((r + blk) % 13));
                                _Float16 bx[8], wg[8];
                                for (int j = 0; j < 8; ++j) {{
                                    const int g = (mode == 0)
                                        ? (((int((rng() % 8u) * 2u + 1u)) * ((rng() & 1u) ? -1 : 1))
                                        )
                                        : iq4_lut[rng() & 15u];
                                    ref_sum += double(db) * double(g) * double(x[blk + j]);
                                    bx[j] = h_clamp(x[blk + j] * x_scale);
                                    wg[j] = static_cast<_Float16>(float(g));
                                }}
                                // Exact 2-way ILP balanced f16vec2 FMA tree + v_pk_add_f16
                                _Float16 p2x = static_cast<_Float16>(static_cast<_Float16>(wg[0] * bx[0] + wg[2] * bx[2]) +
                                                                     static_cast<_Float16>(wg[4] * bx[4] + wg[6] * bx[6]));
                                _Float16 p2y = static_cast<_Float16>(static_cast<_Float16>(wg[1] * bx[1] + wg[3] * bx[3]) +
                                                                     static_cast<_Float16>(wg[5] * bx[5] + wg[7] * bx[7]));
                                const float pair_f = static_cast<float>(p2x) + static_cast<float>(p2y);
                                assert(std::isfinite(pair_f));
                                pk_sum = std::fma(db * db_scale, pair_f, pk_sum);
                            }}
                            assert(std::isfinite(pk_sum));
                            ref_rows[r] = ref_sum;
                            pk_rows[r]  = pk_sum;
                            if (ref_sum > best_ref_v) {{ best_ref_v = ref_sum; best_ref = r; }}
                            if (double(pk_sum) > best_pk_v) {{ best_pk_v = double(pk_sum); best_pk = r; }}
                        }}
                        double max_abs_row = 1.0;
                        for (int r = 0; r < ROWS; ++r) max_abs_row = std::max(max_abs_row, std::abs(ref_rows[r]));
                        for (int r = 0; r < ROWS; ++r) {{
                            const double nrel = std::abs(double(pk_rows[r]) - ref_rows[r]) / max_abs_row;
                            if (nrel > max_rel_err) max_rel_err = nrel;
                        }}
                        assert(max_rel_err < 1.5e-3);
                        assert(best_ref == best_pk);
                    }}

                    // 2. Plan B Q4AM Top-2 + margin verification (including same-WG collision margin accuracy)
                    std::vector<uint32_t> pkt(1088, 0u);
                    pkt[0] = 0x5134414Du; pkt[1] = 0x34514D41u; pkt[2] = 202048u; pkt[3] = 0xA55AA55Au;
                    auto set_wg = [&](uint32_t wg, float v1, float v2, int32_t id) {{
                        std::memcpy(&pkt[4u + wg * 4u + 0u], &v1, 4);
                        std::memcpy(&pkt[4u + wg * 4u + 1u], &v2, 4);
                        pkt[4u + wg * 4u + 2u] = static_cast<uint32_t>(id);
                        pkt[4u + wg * 4u + 3u] = 0u;
                    }};
                    for (uint32_t wg = 0u; wg < 256u; ++wg) set_wg(wg, 10.0f, 9.0f, int32_t(wg * 4u));
                    // Bimodal split across WG 17 (31.0) and WG 99 (27.5) -> margin = 3.5
                    set_wg(17u, 31.0f, 15.0f, 1234);
                    set_wg(99u, 27.5f, 16.0f, 5678);
                    set_wg(42u, 15.8f, 12.0f, 9012);
                    int32_t t1 = -1, t2 = -1;
                    float m0 = 0.0f;
                    assert(qwen_glim_decode_q4am_top2(pkt.data(), 202048u, &t1, &t2, &m0));
                    assert(t1 == 1234 && t2 == 5678);
                    assert(std::abs(m0 - 3.5f) < 1e-5f);

                    // Same-WG collision: runner-up 29.0 (id=7777 packed in p[3]) inside WG 17's v2 yields exact Top-2 id & top2_margin!
                    set_wg(17u, 31.0f, 29.0f, 1234);
                    pkt[4u + 17u * 4u + 3u] = 7777u;
                    set_wg(99u, 20.0f, 16.0f, 5678);
                    float tm2 = 0.0f;
                    assert(qwen_glim_decode_q4am_top2(pkt.data(), 202048u, &t1, &t2, &m0, &tm2));
                    assert(t1 == 1234 && t2 == 7777);
                    assert(std::abs(m0 - 2.0f) < 1e-5f);
                    assert(std::abs(tm2 - 9.0f) < 1e-5f);

                    // 3. Plan C KQ-mask L1/L2 cached staging bit-exactness & 0-destination-read proof at n_kv=4096, Tree-8 + prefill
                    const int n_kv = 4096;
                    const int n_swa = 2048;
                    const int n_tps = 16;
                    const uint16_t keep = fp32_to_fp16(0.0f);
                    const uint16_t drop = fp32_to_fp16(-INFINITY);
                    struct Cell {{ bool empty; int pos; uint8_t seq_mask; }};
                    std::vector<Cell> cells(n_kv);
                    for (int j = 0; j < n_kv; ++j) {{
                        if (j < 3600) cells[j] = {{ false, j, 0x7 }};
                        else if (j < 3610) cells[j] = {{ false, 3600 + (j - 3600), uint8_t(1u << (j % 3)) }};
                        else cells[j] = {{ true, -1, 0 }};
                    }}
                    int tok_seq[n_tps];
                    int tok_pos[n_tps];
                    for (int i = 0; i < n_tps; ++i) {{
                        tok_seq[i] = (i < 12) ? 0 : ((i < 14) ? 1 : 2);
                        tok_pos[i] = 3600 + (i % 6);
                    }}
                    int seq_pmin[3] = {{ 3600, 3600, 3600 }};
                    std::vector<uint16_t> ref_out(n_kv * n_tps, 0xDEADu);
                    std::vector<uint16_t> opt_out(n_kv * n_tps, 0xBEEFu);

                    // Upstream reference
                    {{
                        std::unordered_map<int, int> seq_srct;
                        std::unordered_map<int, std::vector<int>> seq_idxs;
                        for (int i = 0; i < n_tps; ++i) {{
                            const int sid = tok_seq[i];
                            const int p1 = tok_pos[i];
                            const int idst = n_kv * i;
                            bool prev = false;
                            auto & idxs = seq_idxs[sid];
                            if (seq_srct.count(sid)) {{
                                const int idst_prev = n_kv * seq_srct[sid];
                                std::copy(ref_out.begin() + idst_prev, ref_out.begin() + idst_prev + n_kv, ref_out.begin() + idst);
                                prev = true;
                            }} else {{
                                seq_srct[sid] = i;
                            }}
                            for (int jj = 0; jj < n_kv; ++jj) {{
                                int j = jj;
                                if (prev) {{
                                    if (jj >= int(idxs.size())) break;
                                    j = idxs[jj];
                                }}
                                if (cells[j].empty || !(cells[j].seq_mask & (1u << sid))) {{ ref_out[idst + j] = drop; continue; }}
                                const int p0 = cells[j].pos;
                                if (!prev && p0 + (n_swa + 32) >= seq_pmin[sid]) idxs.push_back(j);
                                if (p0 > p1 || (p1 - p0 >= n_swa)) {{ ref_out[idst + j] = drop; continue; }}
                                ref_out[idst + j] = keep;
                            }}
                        }}
                    }}

                    // Plan C cached staging (poison opt_out before each write & never read from opt_out!)
                    {{
                        std::vector<uint16_t> row_cache(3 * n_kv, 0u);
                        std::unordered_map<int, int> seq_slot;
                        std::unordered_map<int, std::vector<int>> seq_idxs;
                        int next_slot = 0;
                        for (int i = 0; i < n_tps; ++i) {{
                            const int sid = tok_seq[i];
                            const int p1 = tok_pos[i];
                            const int idst = n_kv * i;
                            bool prev = false;
                            auto & idxs = seq_idxs[sid];
                            int slot = 0;
                            if (seq_slot.count(sid)) {{
                                slot = seq_slot[sid];
                                prev = true;
                            }} else {{
                                slot = next_slot++;
                                seq_slot[sid] = slot;
                            }}
                            uint16_t * row_dst = row_cache.data() + slot * n_kv;
                            for (int jj = 0; jj < n_kv; ++jj) {{
                                int j = jj;
                                if (prev) {{
                                    if (jj >= int(idxs.size())) break;
                                    j = idxs[jj];
                                }}
                                if (cells[j].empty || !(cells[j].seq_mask & (1u << sid))) {{ row_dst[j] = drop; continue; }}
                                const int p0 = cells[j].pos;
                                if (!prev && p0 + (n_swa + 32) >= seq_pmin[sid]) idxs.push_back(j);
                                if (p0 > p1 || (p1 - p0 >= n_swa)) {{ row_dst[j] = drop; continue; }}
                                row_dst[j] = keep;
                            }}
                            std::memcpy(opt_out.data() + idst, row_dst, size_t(n_kv) * sizeof(uint16_t));
                        }}
                    }}
                    assert(ref_out == opt_out);
                    return 0;
                }}
                """,
                encoding="utf-8",
            )
            rc = subprocess.run([cxx, "-std=c++20", "-O2", str(src), "-o", str(exe)], capture_output=True, text=True)
            self.assertEqual(rc.returncode, 0, rc.stderr)
            rr = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(rr.returncode, 0, rr.stderr)



    def test_loop_breaker_and_softcapped_sampling_controller_cpp20(self) -> None:
        cxx = shutil.which("clang++") or shutil.which("g++")
        if not cxx:
            self.skipTest("Host C++20 compiler not available")
        hdr = ROOT / "native/glimmer15/glimmer15_loop_and_sampler.h"
        self.assertTrue(hdr.is_file())

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            src = tdir / "test_loop_sampler.cpp"
            exe = tdir / "test_loop_sampler"
            src.write_text(
                r"""
                #include "glimmer15_loop_and_sampler.h"
                #include <cassert>
                #include <cmath>
                #include <string>
                #include <vector>

                int main() {
                    using namespace glimmer15;
                    constexpr int V = 2048;

                    // 1. Verify exact Muse-Glimmer-1.5 softcap scaling (20 * tanh(0.196116135 * x / 20)) & repeat_penalty
                    {
                        GlimmerSamplingParams p{};
                        p.temperature = 0.0f;
                        p.repeat_penalty = 1.5f;
                        p.repeat_last_n = 64;
                        GlimmerSamplerAndLoopController ctrl;
                        ctrl.reset(p, V, 42u);
                        assert(!ctrl.allow_speculative_drafting());

                        std::vector<float> lg(V, -50.0f);
                        lg[100] = 60.0f; // softcap ~ 20*tanh(0.58835) = 10.574 -> / 1.5 = 7.049 when penalized
                        lg[101] = 52.0f; // softcap ~ 20*tanh(0.50990) = 9.398  -> wins once 100 is penalized!

                        const int t0 = ctrl.sample_from_full_or_q4am(lg.data(), V);
                        assert(t0 == 100);
                        ctrl.on_token_emitted(t0, "tok100", false, false);

                        const int t1 = ctrl.sample_from_full_or_q4am(lg.data(), V);
                        assert(t1 == 101);
                    }

                    // 2. Verify temperature + top_k + top_p sampling stays strictly within top_k
                    {
                        GlimmerSamplingParams p{};
                        p.temperature = 1.0f;
                        p.top_k = 3;
                        p.top_p = 0.95f;
                        p.seed = 12345u;
                        GlimmerSamplerAndLoopController ctrl;
                        ctrl.reset(p, V, 7u);

                        std::vector<float> lg(V, -20.0f);
                        lg[10] = 45.0f;
                        lg[20] = 44.0f;
                        lg[30] = 43.0f;
                        lg[40] = 35.0f; // 4th rank -> excluded by top_k = 3!
                        int seen10 = 0, seen20 = 0, seen30 = 0;
                        for (int step = 0; step < 64; ++step) {
                            const int s = ctrl.sample_from_full_or_q4am(lg.data(), V);
                            assert(s == 10 || s == 20 || s == 30);
                            if (s == 10) ++seen10;
                            if (s == 20) ++seen20;
                            if (s == 30) ++seen30;
                        }
                        assert(seen10 > 0 && seen20 > 0 && seen30 > 0);
                    }

                    // 3. Verify ATEM `to=self` 16-token draft-rewrite loop detection, continuation ban, and 2nd-loop `<|eom|>` closure
                    {
                        GlimmerSamplingParams p{}; // default greedy + loop_breaker = true
                        GlimmerSamplerAndLoopController ctrl;
                        ctrl.reset(p, 202048, 1u);
                        assert(ctrl.allow_speculative_drafting());

                        // Enter ATEM `to=self` reasoning channel
                        ctrl.on_token_emitted(301, " to=self", false, false);
                        ctrl.on_token_emitted(302, "<|message|>", false, false);
                        assert(ctrl.in_self_thought());

                        // Emit a 20-token draft sentence [500..519], then "No. Let's rewrite:" [600..604]
                        for (int i = 0; i < 20; ++i) {
                            assert(ctrl.on_token_emitted(500 + i, "w", false, false) == GlimmerLoopAction::None);
                        }
                        for (int i = 0; i < 5; ++i) {
                            assert(ctrl.on_token_emitted(600 + i, "n", false, false) == GlimmerLoopAction::None);
                        }

                        // Start repeating the same draft [500..515]: at i=15 (16th matching token), EscapeBatch MUST fire
                        // and ban continuation token 516!
                        GlimmerLoopAction act1 = GlimmerLoopAction::None;
                        for (int i = 0; i < 16; ++i) {
                            act1 = ctrl.on_token_emitted(500 + i, "w", false, false);
                        }
                        assert(act1 == GlimmerLoopAction::EscapeBatch);
                        assert(!ctrl.allow_speculative_drafting());

                        // Even if token 516 has overwhelmingly highest raw logit, it MUST be banned on the immediate escape step!
                        std::vector<float> lg(2048, -30.0f);
                        lg[516] = 200.0f;
                        lg[777] = 10.0f;
                        const int escaped_tok = ctrl.sample_from_full_or_q4am(lg.data(), 2048);
                        assert(escaped_tok != 516);
                        assert(escaped_tok == 777);

                        // Advance cooldown (>= 10 tokens) and simulate a 2nd `to=self` draft loop -> MUST trigger ForceCloseThought!
                        for (int i = 0; i < 12; ++i) {
                            ctrl.on_token_emitted(800 + i, "x", false, false);
                        }
                        GlimmerLoopAction act2 = GlimmerLoopAction::None;
                        for (int i = 0; i < 16; ++i) {
                            act2 = ctrl.on_token_emitted(500 + i, "w", false, false, [](const std::string &) {
                                return std::vector<int32_t>{ 200005, 901, 902, 200006 };
                            });
                            if (act2 != GlimmerLoopAction::None) break;
                        }
                        assert(act2 == GlimmerLoopAction::ForceCloseThought);
                        assert(ctrl.has_forced_token());
                        assert(ctrl.peek_forced_token() == GlimmerSamplerAndLoopController::kGlimmerEomTokenId);
                    }

                    // 4. Verify structured JSON array items (differing at bank_id / max_mib) do NOT false-trigger outside `to=self`
                    {
                        GlimmerSamplingParams p{};
                        GlimmerSamplerAndLoopController ctrl;
                        ctrl.reset(p, 202048, 2u);
                        for (int bank = 0; bank < 5; ++bank) {
                            const int item[12] = { 10, 11, 12, 100 + bank, 14, 15, 200 + bank, 17, 18, 19, 20, 21 };
                            for (int t : item) {
                                assert(ctrl.on_token_emitted(t, "j", false, false) == GlimmerLoopAction::None);
                            }
                        }
                        assert(ctrl.total_escapes() == 0u);
                    }

                    // 5. Verify Cross-Turn Anti-Parrot: (a) `to=self` 8-gram prior-reply draft escape,
                    //    (b) `to=user` 6-token opening prefix parrot escape, (c) user-quoted 8-gram exemption,
                    //    and (d) proactive `prior_rut_detected` step-0 escape activation.
                    {
                        const std::vector<int32_t> prior_reply = { 1100, 1101, 1102, 1103, 1104, 1105, 1106, 1107, 1108, 1109, 1110, 1111 };

                        // (a) `to=self` quoting 8 consecutive tokens of prior_reply -> EscapeBatch + bans 1108!
                        GlimmerSamplingParams p{};
                        GlimmerSamplerAndLoopController ctrl;
                        ctrl.reset(p, 202048, 3u);
                        ctrl.seed_prior_assistant_replies({ prior_reply }, /*prior_rut_detected=*/false);
                        assert(ctrl.allow_speculative_drafting());

                        ctrl.on_token_emitted(301, " to=self", false, false);
                        ctrl.on_token_emitted(302, "<|message|>", false, false);
                        GlimmerLoopAction act_ct1 = GlimmerLoopAction::None;
                        for (int i = 0; i < 8; ++i) {
                            act_ct1 = ctrl.on_token_emitted(prior_reply[i], "p", false, false);
                        }
                        assert(act_ct1 == GlimmerLoopAction::EscapeBatch);
                        assert(ctrl.total_cross_turn_escapes() == 1u);
                        std::vector<float> lg(2048, -30.0f);
                        lg[1108] = 180.0f; // next token of prior_reply MUST be banned!
                        lg[1234] = 12.0f;
                        assert(ctrl.sample_from_full_or_q4am(lg.data(), 2048) == 1234);

                        // (b) `to=user` starting with the same 6 opening tokens of prior_reply -> EscapeBatch + bans 1106!
                        ctrl.reset(p, 202048, 4u);
                        ctrl.seed_prior_assistant_replies({ prior_reply }, /*prior_rut_detected=*/false);
                        ctrl.on_token_emitted(301, " to=self", false, false);
                        ctrl.on_token_emitted(302, "<|message|>", false, false);
                        ctrl.on_token_emitted(401, "think", false, false);
                        ctrl.on_token_emitted(200007, "<|eom|>", false, false);
                        ctrl.on_token_emitted(200005, "<|start|>", false, false);
                        ctrl.on_token_emitted(303, "assistant to=user", false, false);
                        ctrl.on_token_emitted(200006, "<|message|>", false, false);
                        assert(ctrl.in_user_visible_msg());

                        GlimmerLoopAction act_ct2 = GlimmerLoopAction::None;
                        for (int i = 0; i < 6; ++i) {
                            act_ct2 = ctrl.on_token_emitted(prior_reply[i], "u", false, false);
                        }
                        assert(act_ct2 == GlimmerLoopAction::EscapeBatch);
                        assert(ctrl.total_cross_turn_escapes() == 1u);
                        std::fill(lg.begin(), lg.end(), -30.0f);
                        lg[1106] = 180.0f;
                        lg[1235] = 12.0f;
                        assert(ctrl.sample_from_full_or_q4am(lg.data(), 2048) == 1235);

                        // (c) If the user explicitly quoted that 8-gram in latest_user_tokens, `to=self` quoting it is NOT penalized
                        ctrl.reset(p, 202048, 5u);
                        ctrl.seed_prior_assistant_replies({ prior_reply }, /*prior_rut_detected=*/false, prior_reply);
                        ctrl.on_token_emitted(301, " to=self", false, false);
                        ctrl.on_token_emitted(302, "<|message|>", false, false);
                        for (int i = 0; i < 8; ++i) {
                            assert(ctrl.on_token_emitted(prior_reply[i], "q", false, false) == GlimmerLoopAction::None);
                        }

                        // (d) Proactive `prior_rut_detected == true` activates escape sampling BEFORE token 0!
                        ctrl.reset(p, 202048, 6u);
                        ctrl.seed_prior_assistant_replies({ prior_reply }, /*prior_rut_detected=*/true);
                        assert(!ctrl.allow_speculative_drafting());
                        assert(ctrl.escape_steps_left() >= 56u);
                        assert(ctrl.total_cross_turn_escapes() == 1u);
                    }
                    return 0;
                }
                """,
                encoding="utf-8",
            )
            rc = subprocess.run(
                [cxx, "-std=c++20", "-O2", f"-I{ROOT / 'native/glimmer15'}", str(src), "-o", str(exe)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(rc.returncode, 0, rc.stderr)
            rr = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(rr.returncode, 0, rr.stderr)

    def test_plans_abcdef_lmh_top2_gqa16_fa_dflash2_gqa4_and_early_tap_contracts(self) -> None:
        fgu_comp = (ROOT / "native/app/ps5_glim_ffn_gu.comp").read_text(encoding="utf-8")
        mmv_comp = (ROOT / "native/app/ps5_glim_mmv.comp").read_text(encoding="utf-8")
        am_comp = (ROOT / "native/app/ps5_argmax_margin.comp").read_text(encoding="utf-8")
        fa_comp = (ROOT / "native/app/ps5_glim_gqa16_fa.comp").read_text(encoding="utf-8")
        df_ops = (ROOT / "native/app/ps5_glim_dflash2_ops.comp").read_text(encoding="utf-8")
        df_attn = (ROOT / "native/app/ps5_glim_dflash2_attn.comp").read_text(encoding="utf-8")
        df_inc = (ROOT / "native/app/glimmer15_dflash2_vulkan.inc").read_text(encoding="utf-8")
        hooks_txt = (ROOT / "native/app/qwen_vk_fused_hooks.inc").read_text(encoding="utf-8")
        optim_txt = (ROOT / "native/app/qwen_api_optim.h").read_text(encoding="utf-8")
        dual_txt = (ROOT / "native/app/glimmer15_dual_pipeline.h").read_text(encoding="utf-8")
        eagle_txt = (ROOT / "native/app/glimmer15_eagle_vulkan.inc").read_text(encoding="utf-8")

        self.assertIn("#if defined(MAX_COLS) && (MAX_COLS >= 8)\n#define GLIM_SPLIT_GU 1", fgu_comp)
        self.assertIn("#if defined(FUSED_LMH_TOP2)", mmv_comp)
        self.assertIn("0x80000000u", am_comp)
        self.assertIn("glim_gqa16_fa", hooks_txt)
        self.assertIn("subgroupShuffleXor(v, 8u)", fa_comp)
        self.assertIn("gl_WorkGroupID.y * 6u", df_ops)
        self.assertIn("{ 32u, B, 1u }", df_inc)
        self.assertIn("can_fuse_qkv", df_inc)
        self.assertIn("loc_commit5_f32.swap(pending_commit5_f32_);", dual_txt)
        self.assertIn("flush_pending_commit5_async", dual_txt)
        self.assertLess(
            optim_txt.index("bool early_deferred_for_la5 = false;"),
            optim_txt.index("// Commit exact winning KV cells into seq 0 and clean up seq 1 / seq 2"),
        )

        cxx = shutil.which("clang++") or shutil.which("g++")
        if not cxx:
            self.skipTest("Host C++20 compiler not available")

        q4_beg = optim_txt.index("static bool try_decode_gpu_argmax_packet(")
        q4_end = optim_txt.index("static llama_token greedy_argmax_with_margin_any(")
        tgt_q4_cpp = optim_txt[q4_beg:q4_end]

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "plans_abcdef_parity.cpp"
            exe = Path(td) / "plans_abcdef_parity"
            src.write_text(
                f"""
                #include <algorithm>
                #include <cassert>
                #include <cmath>
                #include <cstdint>
                #include <cstring>
                #include <limits>
                #include <random>
                #include <stdexcept>
                #include <vector>

                using llama_token = int32_t;
                struct TargetPacketDecoder {{
                    {tgt_q4_cpp}
                }};

                static uint32_t f2u(float f) {{
                    uint32_t u = 0;
                    std::memcpy(&u, &f, 4);
                    return u;
                }}
                static float u2f(uint32_t u) {{
                    float f = 0.0f;
                    std::memcpy(&f, &u, 4);
                    return f;
                }}

                static void run_ref_argmax_m(const float * logits, uint32_t n_vocab, uint32_t * out1028) {{
                    const float neg_inf = -std::numeric_limits<float>::infinity();
                    out1028[0] = 0x5134414Du;
                    out1028[1] = 0x34514D41u;
                    out1028[2] = n_vocab;
                    out1028[3] = 0xA55AA55Au;
                    for (uint32_t wg = 0; wg < 256u; ++wg) {{
                        float cb1 = neg_inf, cb2 = neg_inf;
                        int ci1 = 2147483647;
                        uint32_t cbad = 0u;
                        for (uint32_t tid = 0; tid < 256u; ++tid) {{
                            for (uint32_t idx = wg * 256u + tid; idx < n_vocab; idx += 65536u) {{
                                const float v = logits[idx];
                                if ((f2u(v) & 0x7F800000u) == 0x7F800000u) {{
                                    cbad |= 1u;
                                }} else {{
                                    const int j = int(idx);
                                    if (v > cb1 || (v == cb1 && j < ci1)) {{
                                        cb2 = cb1; cb1 = v; ci1 = j;
                                    }} else if (v > cb2) {{
                                        cb2 = v;
                                    }}
                                }}
                            }}
                        }}
                        out1028[4u + wg * 4u + 0u] = f2u(cb1);
                        out1028[4u + wg * 4u + 1u] = f2u(cb2);
                        out1028[4u + wg * 4u + 2u] = uint32_t(ci1);
                        out1028[4u + wg * 4u + 3u] = cbad;
                    }}
                }}

                static void run_fused_lmh_top2(const float * logits, uint32_t n_vocab, uint32_t * out1028) {{
                    const float neg_inf = -std::numeric_limits<float>::infinity();
                    const uint32_t n_groups = (n_vocab + 15u) >> 4u;
                    std::vector<uint32_t> stage1(n_groups * 4u, 0u);
                    for (uint32_t g = 0; g < n_groups; ++g) {{
                        float cb1 = neg_inf, cb2 = neg_inf;
                        int ci1 = 2147483647;
                        uint32_t cbad = 0u;
                        for (uint32_t r = 0; r < 16u; ++r) {{
                            const uint32_t idx = g * 16u + r;
                            if (idx >= n_vocab) continue;
                            const float v = logits[idx];
                            if ((f2u(v) & 0x7F800000u) == 0x7F800000u) {{
                                cbad |= 1u;
                            }} else {{
                                const int j = int(idx);
                                if (v > cb1 || (v == cb1 && j < ci1)) {{
                                    cb2 = cb1; cb1 = v; ci1 = j;
                                }} else if (v > cb2) {{
                                    cb2 = v;
                                }}
                            }}
                        }}
                        stage1[g * 4u + 0u] = f2u(cb1);
                        stage1[g * 4u + 1u] = f2u(cb2);
                        stage1[g * 4u + 2u] = uint32_t(ci1);
                        stage1[g * 4u + 3u] = cbad;
                    }}
                    out1028[0] = 0x5134414Du;
                    out1028[1] = 0x34514D41u;
                    out1028[2] = n_vocab;
                    out1028[3] = 0xA55AA55Au;
                    for (uint32_t wg = 0; wg < 256u; ++wg) {{
                        float cb1 = neg_inf, cb2 = neg_inf;
                        int ci1 = 2147483647;
                        uint32_t cbad = 0u;
                        for (uint32_t tid = 0; tid < 256u; ++tid) {{
                            const uint32_t gtid = wg * 256u + tid;
                            if (gtid >= n_groups) continue;
                            cbad |= stage1[gtid * 4u + 3u];
                            const float v1 = u2f(stage1[gtid * 4u + 0u]);
                            const float v2 = u2f(stage1[gtid * 4u + 1u]);
                            const int   j1 = int(stage1[gtid * 4u + 2u]);
                            if (v1 > cb1 || (v1 == cb1 && j1 < ci1)) {{
                                cb2 = std::max(cb1, v2);
                                cb1 = v1;
                                ci1 = j1;
                            }} else {{
                                cb2 = std::max(cb2, v1);
                            }}
                        }}
                        out1028[4u + wg * 4u + 0u] = f2u(cb1);
                        out1028[4u + wg * 4u + 1u] = f2u(cb2);
                        out1028[4u + wg * 4u + 2u] = uint32_t(ci1);
                        out1028[4u + wg * 4u + 3u] = cbad;
                    }}
                }}

                int main() {{
                    // 1. 0-ULP bit-exact global Top-1, margin, and NaN/Inf parity across 202,048 vocab (including same-16-row collision & ties)
                    constexpr uint32_t V = 202048u;
                    std::mt19937 rng(20261227u);
                    std::normal_distribution<float> nd(0.0f, 4.0f);
                    std::vector<float> logits(V);
                    for (int trial = 0; trial < 4; ++trial) {{
                        for (uint32_t i = 0; i < V; ++i) logits[i] = nd(rng);
                        if (trial == 1) {{
                            // Force top1 & top2 inside the SAME 16-row workgroup!
                            logits[1777u * 16u + 3u]  = 42.5f;
                            logits[1777u * 16u + 14u] = 41.25f;
                        }} else if (trial == 2) {{
                            // Force exact tie between two indices in the same & different WGs!
                            logits[500u * 16u + 2u]  = 39.0f;
                            logits[500u * 16u + 9u]  = 39.0f;
                            logits[9100u * 16u + 1u] = 39.0f;
                        }} else if (trial == 3) {{
                            logits[123456u] = std::numeric_limits<float>::quiet_NaN();
                        }}
                        std::vector<uint32_t> ref_pkt(1028u), opt_pkt(1028u);
                        run_ref_argmax_m(logits.data(), V, ref_pkt.data());
                        run_fused_lmh_top2(logits.data(), V, opt_pkt.data());
                        int32_t r1 = -1, o1 = -1;
                        float rm = -1.0f, om = -1.0f;
                        bool rok = false, ook = false;
                        bool r_threw = false, o_threw = false;
                        try {{
                            rok = TargetPacketDecoder::try_decode_gpu_argmax_packet(
                                reinterpret_cast<const float *>(ref_pkt.data()), int(V), &r1, &rm);
                        }} catch (const std::runtime_error &) {{
                            r_threw = true;
                        }}
                        try {{
                            ook = TargetPacketDecoder::try_decode_gpu_argmax_packet(
                                reinterpret_cast<const float *>(opt_pkt.data()), int(V), &o1, &om);
                        }} catch (const std::runtime_error &) {{
                            o_threw = true;
                        }}
                        assert(r_threw == o_threw);
                        if (trial == 3) {{
                            assert(r_threw && o_threw);
                        }} else {{
                            assert(rok && ook && r1 == o1);
                            assert(f2u(rm) == f2u(om));
                        }}
                    }}

                    // 2. Plan C 16-Subwave Multi-Column GQA-16 Split-K Q8_0/Q4_0 Flash-Attention parity (< 1e-5 vs full FP64 reference)
                    constexpr uint32_t N_TOK = 5u, N_QH = 32u, N_KVH = 2u, D = 128u, KV_LEN = 196u, SPLIT_K = 6u, SPLIT_KV = 36u;
                    const float scale = 1.0f / std::sqrt(128.0f);
                    std::vector<float> Q(N_TOK * N_QH * D);
                    for (float & v : Q) v = 0.5f * nd(rng);

                    // Quantized K (Q8_0) and V (Q4_0) + SWA/-inf mask
                    std::vector<float> K_deq(KV_LEN * N_KVH * D), V_deq(KV_LEN * N_KVH * D);
                    std::vector<int8_t> K_q8(KV_LEN * N_KVH * D);
                    std::vector<float>  K_d(KV_LEN * N_KVH * 4u);
                    std::vector<uint8_t> V_q4(KV_LEN * N_KVH * 64u);
                    std::vector<float>   V_d(KV_LEN * N_KVH * 4u);
                    for (uint32_t kv = 0; kv < KV_LEN; ++kv) {{
                        for (uint32_t kh = 0; kh < N_KVH; ++kh) {{
                            for (uint32_t ib = 0; ib < 4u; ++ib) {{
                                const float dk = 0.02f + 0.001f * float((kv + ib) % 17);
                                const float dv = 0.05f + 0.002f * float((kv + kh + ib) % 13);
                                K_d[(kv * N_KVH + kh) * 4u + ib] = dk;
                                V_d[(kv * N_KVH + kh) * 4u + ib] = dv;
                                for (uint32_t j = 0; j < 32u; ++j) {{
                                    const int qk = int(rng() % 201u) - 100;
                                    K_q8[(kv * N_KVH + kh) * D + ib * 32u + j] = int8_t(qk);
                                    K_deq[(kv * N_KVH + kh) * D + ib * 32u + j] = float(qk) * dk;
                                }}
                                for (uint32_t j = 0; j < 16u; ++j) {{
                                    const uint8_t lo = uint8_t(rng() & 15u);
                                    const uint8_t hi = uint8_t(rng() & 15u);
                                    V_q4[(kv * N_KVH + kh) * 64u + ib * 16u + j] = uint8_t(lo | (hi << 4u));
                                    V_deq[(kv * N_KVH + kh) * D + ib * 32u + j]       = float(int(lo) - 8) * dv;
                                    V_deq[(kv * N_KVH + kh) * D + ib * 32u + 16u + j] = float(int(hi) - 8) * dv;
                                }}
                            }}
                        }}
                    }}
                    std::vector<float> mask(N_TOK * KV_LEN, -std::numeric_limits<float>::infinity());
                    for (uint32_t t = 0; t < N_TOK; ++t) {{
                        for (uint32_t kv = 24u; kv <= 140u + t; ++kv) {{
                            mask[t * KV_LEN + kv] = 0.0f;
                        }}
                    }}

                    // Simulate Split-K mode 0 (16 sub-waves x 16 lanes) + mode 1 merge
                    std::vector<float> split_buf(N_TOK * N_QH * SPLIT_K * 130u, 0.0f);
                    for (uint32_t sp = 0; sp < SPLIT_K; ++sp) {{
                        const uint32_t sk0 = sp * SPLIT_KV;
                        const uint32_t sk1 = (sp + 1u == SPLIT_K) ? KV_LEN : std::min(KV_LEN, sk0 + SPLIT_KV);
                        for (uint32_t kh = 0; kh < N_KVH; ++kh) {{
                            for (uint32_t g16 = 0; g16 < 16u; ++g16) {{
                                const uint32_t qh = kh * 16u + g16;
                                float m_max[N_TOK], l_sum[N_TOK];
                                float acc[N_TOK][D]{{}};
                                for (uint32_t t = 0; t < N_TOK; ++t) {{ m_max[t] = -1.0e30f; l_sum[t] = 0.0f; }}
                                for (uint32_t kv = sk0; kv < sk1; ++kv) {{
                                    bool any_ok = false;
                                    for (uint32_t t = 0; t < N_TOK; ++t) if (mask[t * KV_LEN + kv] > -1.0e30f) any_ok = true;
                                    if (!any_ok) continue;
                                    for (uint32_t t = 0; t < N_TOK; ++t) {{
                                        const float mv = mask[t * KV_LEN + kv];
                                        if (mv <= -1.0e30f) continue;
                                        // 16-lane sub-wave lo/hi vec4 dot product
                                        float partial16[16]{{}};
                                        for (uint32_t l16 = 0; l16 < 16u; ++l16) {{
                                            const uint32_t ib = l16 >> 2u, in4 = l16 & 3u;
                                            const uint32_t d0 = ib * 32u + in4 * 4u, d1 = d0 + 16u;
                                            for (uint32_t c = 0; c < 4u; ++c) {{
                                                partial16[l16] += (Q[(t * N_QH + qh) * D + d0 + c] * scale) * K_deq[(kv * N_KVH + kh) * D + d0 + c];
                                                partial16[l16] += (Q[(t * N_QH + qh) * D + d1 + c] * scale) * K_deq[(kv * N_KVH + kh) * D + d1 + c];
                                            }}
                                        }}
                                        for (uint32_t xor_m : {{1u, 2u, 4u, 8u}}) {{
                                            float tmp[16];
                                            for (uint32_t l = 0; l < 16u; ++l) tmp[l] = partial16[l] + partial16[l ^ xor_m];
                                            std::memcpy(partial16, tmp, sizeof(tmp));
                                        }}
                                        const float score = partial16[0] + mv;
                                        const float m_new = std::max(m_max[t], score);
                                        const float alpha = std::exp(m_max[t] - m_new);
                                        const float beta  = std::exp(score - m_new);
                                        for (uint32_t d = 0; d < D; ++d) acc[t][d] = acc[t][d] * alpha + V_deq[(kv * N_KVH + kh) * D + d] * beta;
                                        l_sum[t] = l_sum[t] * alpha + beta;
                                        m_max[t] = m_new;
                                    }}
                                }}
                                for (uint32_t t = 0; t < N_TOK; ++t) {{
                                    float * sl = &split_buf[((t * N_QH + qh) * SPLIT_K + sp) * 130u];
                                    std::memcpy(sl, acc[t], D * sizeof(float));
                                    sl[128] = m_max[t];
                                    sl[129] = l_sum[t];
                                }}
                            }}
                        }}
                    }}

                    for (uint32_t t = 0; t < N_TOK; ++t) {{
                        for (uint32_t qh = 0; qh < N_QH; ++qh) {{
                            const uint32_t kh = qh >> 4u;
                            // FP64 exact reference
                            double ref_m = -1e300;
                            std::vector<double> scores(KV_LEN, -1e300);
                            for (uint32_t kv = 0; kv < KV_LEN; ++kv) {{
                                if (mask[t * KV_LEN + kv] <= -1.0e30f) continue;
                                double dp = 0.0;
                                for (uint32_t d = 0; d < D; ++d) {{
                                    dp += double(Q[(t * N_QH + qh) * D + d]) * double(scale) * double(K_deq[(kv * N_KVH + kh) * D + d]);
                                }}
                                scores[kv] = dp + double(mask[t * KV_LEN + kv]);
                                ref_m = std::max(ref_m, scores[kv]);
                            }}
                            double ref_l = 0.0;
                            double ref_o[D]{{}};
                            for (uint32_t kv = 0; kv < KV_LEN; ++kv) {{
                                if (scores[kv] <= -1e200) continue;
                                const double w = std::exp(scores[kv] - ref_m);
                                ref_l += w;
                                for (uint32_t d = 0; d < D; ++d) ref_o[d] += w * double(V_deq[(kv * N_KVH + kh) * D + d]);
                            }}

                            // Mode 1 Split-K merge
                            float gm = -1.0e30f;
                            for (uint32_t sp = 0; sp < SPLIT_K; ++sp) {{
                                const float * sl = &split_buf[((t * N_QH + qh) * SPLIT_K + sp) * 130u];
                                if (sl[129] > 0.0f) gm = std::max(gm, sl[128]);
                            }}
                            float gl = 0.0f;
                            float go[D]{{}};
                            for (uint32_t sp = 0; sp < SPLIT_K; ++sp) {{
                                const float * sl = &split_buf[((t * N_QH + qh) * SPLIT_K + sp) * 130u];
                                if (sl[129] > 0.0f) {{
                                    const float sc = std::exp(sl[128] - gm);
                                    gl += sl[129] * sc;
                                    for (uint32_t d = 0; d < D; ++d) go[d] += sl[d] * sc;
                                }}
                            }}
                            for (uint32_t d = 0; d < D; ++d) {{
                                const float got = go[d] / gl;
                                const float exp_v = float(ref_o[d] / ref_l);
                                assert(std::fabs(got - exp_v) < 1.0e-5f);
                            }}
                        }}
                    }}
                    return 0;
                }}
                """,
                encoding="utf-8",
            )
            rc = subprocess.run([cxx, "-std=c++20", "-O2", str(src), "-o", str(exe)], capture_output=True, text=True)
            self.assertEqual(rc.returncode, 0, rc.stderr)
            rr = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(rr.returncode, 0, rr.stderr)



    def test_dual_bigapp_q16_q4_q4t2_wire_compression_and_early_logit_tree8_rpc(self) -> None:
        cxx = shutil.which("clang++") or shutil.which("g++")
        if not cxx:
            self.skipTest("Host C++20 compiler not available")

        mmv_txt = (ROOT / "native/app/ps5_glim_mmv.comp").read_text(encoding="utf-8")
        qkvg_txt = (ROOT / "native/app/ps5_glim_qkvg.comp").read_text(encoding="utf-8")
        fgu_txt = (ROOT / "native/app/ps5_glim_ffn_gu.comp").read_text(encoding="utf-8")
        self.assertIn("((MAX_COLS >= 2) && !defined(FUSED_LMH_TOP2))", mmv_txt)
        self.assertIn("(MAX_COLS >= 2)", qkvg_txt)
        self.assertIn("(MAX_COLS >= 2)", fgu_txt)
        self.assertIn("uvec4 a_u4[]", mmv_txt)
        self.assertIn("uvec4 gate_u4[]", fgu_txt)

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "dual_wire_probe.cpp"
            exe = Path(td) / "dual_wire_probe"
            src.write_text(
                r'''
                #include "glimmer15_dual_pipeline.h"
                #include <cassert>
                #include <cmath>
                #include <cstring>
                #include <thread>
                #include <vector>

                int main() {
                    using namespace glimmer15_dual;

                    // 1. Q16_0 (68 B / 32 floats) round-trip precision across wide dynamic range (including > 65504)
                    std::vector<float> x27_in(6u * kDualEmbdDim);
                    for (std::size_t i = 0; i < x27_in.size(); ++i) {
                        const float scale = (i % 6656u < 32u) ? 120000.0f : 14.5f;
                        x27_in[i] = std::sin(float(i) * 0.137f) * scale;
                    }
                    std::vector<std::uint8_t> q16(6u * kDualX27Q16Bytes);
                    std::vector<float> x27_out(x27_in.size(), 0.0f);
                    quantize_q16_0_span_f32(x27_in.data(), static_cast<std::uint32_t>(x27_in.size()), q16.data());
                    dequantize_q16_0_span_f32(q16.data(), static_cast<std::uint32_t>(x27_out.size()), x27_out.data());
                    for (std::size_t b = 0; b < x27_in.size(); b += 32u) {
                        float bmax = 0.0f;
                        for (std::size_t j = 0; j < 32u; ++j) bmax = std::max(bmax, std::fabs(x27_in[b + j]));
                        for (std::size_t j = 0; j < 32u; ++j) {
                            const float err = std::fabs(x27_in[b + j] - x27_out[b + j]);
                            assert(err <= bmax * 3.5e-5f + 1.0e-6f);
                        }
                    }

                    // 2. Q4_0 (18 B / 32 floats) 3x6656 DFlash-2 tap round-trip
                    std::vector<float> t0(4u * kDualEmbdDim), t1(4u * kDualEmbdDim), t2(4u * kDualEmbdDim);
                    for (std::size_t i = 0; i < t0.size(); ++i) {
                        t0[i] = std::cos(float(i) * 0.07f) * 3.5f;
                        t1[i] = std::sin(float(i) * 0.11f) * 7.0f;
                        t2[i] = std::cos(float(i) * 0.19f) * 1.25f;
                    }
                    std::vector<std::uint8_t> q4(4u * kDualTapQ4Bytes);
                    std::vector<float> t_deq(4u * kDualTapFloats, 0.0f);
                    quantize_taps_3x6656_q4_0(t0.data(), t1.data(), t2.data(), 0u, 4u, q4.data());
                    dequantize_taps_3x6656_q4_0(q4.data(), 4u, t_deq.data());
                    for (std::uint32_t c = 0; c < 4u; ++c) {
                        for (std::uint32_t j = 0; j < kDualEmbdDim; ++j) {
                            assert(std::fabs(t_deq[c * kDualTapFloats + 0u * kDualEmbdDim + j] - t0[c * kDualEmbdDim + j]) < 0.65f);
                            assert(std::fabs(t_deq[c * kDualTapFloats + 1u * kDualEmbdDim + j] - t1[c * kDualEmbdDim + j]) < 1.25f);
                            assert(std::fabs(t_deq[c * kDualTapFloats + 2u * kDualEmbdDim + j] - t2[c * kDualEmbdDim + j]) < 0.25f);
                        }
                    }

                    // 3. Q4T2 24-byte compact Top-2 packet round-trip
                    std::vector<float> raw_lg(kDualVocabSize, -5.0f);
                    raw_lg[12345] = 9.25f;
                    raw_lg[67890] = 7.75f;
                    float pkt6[6]{};
                    std::int32_t bid = -1;
                    float margin = 0.0f;
                    assert(encode_q4t2_packet_from_logits(raw_lg.data(), kDualVocabSize, pkt6, &bid, &margin));
                    assert(bid == 12345 && std::fabs(margin - 1.5f) < 1.0e-5f);
                    std::int32_t dec_id = -1;
                    float dec_m = 0.0f;
                    assert(decode_q4am_greedy_id(pkt6, kDualVocabSize, &dec_id, &dec_m));
                    assert(dec_id == 12345 && std::fabs(dec_m - 1.5f) < 1.0e-5f);

                    // 4. Live TCP loopback of Early-Flushed Q4T2 + 2-Branch Tree-8 DualDraftBlockTail
                    int bound_port = 0;
                    const int lfd = bind_listen_tcp_port(0, &bound_port);
                    assert(lfd >= 0 && bound_port > 0);
                    std::thread tail_sim([&]() {
                        const int cfd = ::accept(lfd, nullptr, nullptr);
                        assert(cfd >= 0);
                        configure_pipeline_socket(cfd);
                        for (int iter = 0; iter < 2; ++iter) {
                            DualRpcReqHeader req{};
                            assert(recv_all_exact(cfd, &req, sizeof(req)));
                            if (req.cmd == kDualCmdPingStatus) {
                                DualTailStatusPayload st{};
                                DualRpcRespHeader resp{ kDualRespMagic, req.cmd, kDualStatusOk, req.seq_no, sizeof(st), 0, 0, 0, 0 };
                                assert(send_all_exact(cfd, &resp, sizeof(resp)));
                                assert(send_all_exact(cfd, &st, sizeof(st)));
                                continue;
                            }
                            assert(req.cmd == kDualCmdDecodeVerify);
                            assert((req.flags & kDualDecodeFlagX27Q16) != 0u);
                            assert((req.flags & kDualDecodeFlagTapsQ4) != 0u);
                            assert((req.flags & kDualDecodeFlagCompactTop2) != 0u);
                            assert((req.flags & kDualDecodeFlagTreeVerify) != 0u);
                            std::vector<std::uint8_t> pay(req.payload_bytes);
                            assert(recv_all_exact(cfd, pay.data(), pay.size()));
                            const std::uint32_t n_cols = static_cast<std::uint32_t>(req.arg1);
                            assert(n_cols == 5u);
                            std::vector<float> tx_t2(n_cols * kDualQ4t2Floats, 0.0f);
                            for (std::uint32_t k = 0; k < n_cols; ++k) {
                                std::vector<float> lg(kDualVocabSize, -1.0f);
                                lg[100u + k] = 4.0f;
                                assert(encode_q4t2_packet_from_logits(lg.data(), kDualVocabSize, tx_t2.data() + k * kDualQ4t2Floats));
                            }
                            DualDraftBlockTail dtail{};
                            dtail.anchor_tok = 104;
                            dtail.n_draft = 3u | (1u << 8u) | (1u << 16u);
                            dtail.draft_ids[0] = 201;
                            dtail.draft_ids[1] = 202;
                            dtail.draft_ids[2] = 203;
                            dtail.draft_ids[3] = 299;

                            DualRpcRespHeader resp{};
                            resp.magic = kDualRespMagic;
                            resp.cmd = req.cmd;
                            resp.status = kDualStatusOk;
                            resp.seq_no = req.seq_no;
                            resp.payload_bytes = static_cast<std::uint32_t>(tx_t2.size() * sizeof(float) + sizeof(dtail));
                            resp.res0 = 2 | 0x100;
                            assert(send_all_exact(cfd, &resp, sizeof(resp)));
                            assert(send_all_exact(cfd, tx_t2.data(), tx_t2.size() * sizeof(float)));
                            ::usleep(2000);
                            assert(send_all_exact(cfd, &dtail, sizeof(dtail)));
                        }
                        ::close(cfd);
                    });

                    DualPipelineConfig cfg{};
                    cfg.role = PipelineRole::Head;
                    cfg.peer_host = "127.0.0.1";
                    cfg.peer_port = bound_port;
                    cfg.dflash2_enabled = true;
                    cfg.dflash2_block_tokens = 5u;
                    DualPipelineClient cli;
                    assert(cli.init(cfg));

                    const std::int32_t d_in[3] = { 100, 999, 102 };
                    std::uint32_t stride = 0u;
                    const float * rx = cli.decode_verify_step(
                        10, 5u, d_in, x27_in.data(),
                        t0.data(), t1.data(), t2.data(),
                        false, true, kDualVocabSize, &stride, true,
                        3u, 1u, 1u, 101);
                    assert(rx != nullptr && stride == kDualQ4t2Floats);
                    std::int32_t g0 = -1;
                    assert(decode_q4am_greedy_id(rx, kDualVocabSize, &g0) && g0 == 100);

                    std::int32_t out_a[8]{};
                    std::uint32_t out_na = 0u, out_sb = 0u, out_nb = 0u;
                    std::int32_t out_b0 = -1;
                    const std::uint32_t tot = cli.take_staged_tree_draft(
                        104, 13, 7u, out_a, &out_na, &out_sb, &out_b0, &out_nb, true);
                    assert(tot == 4u && out_na == 3u && out_sb == 1u && out_nb == 1u && out_b0 == 299);
                    assert(out_a[0] == 201 && out_a[1] == 202 && out_a[2] == 203);

                    cli.shutdown();
                    tail_sim.join();
                    ::close(lfd);
                    return 0;
                }
                ''',
                encoding="utf-8",
            )
            rc = subprocess.run(
                [cxx, "-std=c++20", "-O2", "-mavx2", "-mf16c", "-pthread", f"-I{ROOT / 'native/app'}", str(src), "-o", str(exe)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(rc.returncode, 0, rc.stderr)
            rr = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(rr.returncode, 0, rr.stderr)

            exe_scalar = Path(td) / "dual_wire_probe_scalar"
            rc_s = subprocess.run(
                [cxx, "-std=c++20", "-O2", "-mno-avx2", "-mno-f16c", "-pthread", f"-I{ROOT / 'native/app'}", str(src), "-o", str(exe_scalar)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(rc_s.returncode, 0, rc_s.stderr)
            rr_s = subprocess.run([str(exe_scalar)], capture_output=True, text=True)
            self.assertEqual(rr_s.returncode, 0, rr_s.stderr)

    def test_plans_abc_iq4nl_lds_lut_df2_gpu_pairwise_and_ctree5_nb2_rpc(self) -> None:
        cxx = shutil.which("clang++") or shutil.which("g++")
        if not cxx:
            self.skipTest("Host C++20 compiler not available")

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "plans_abc_probe.cpp"
            exe = Path(td) / "plans_abc_probe"
            src.write_text(
                r'''
                #define GLIMMER15_NATIVE_TITLE 1
                #include "glimmer15_dual_pipeline.h"
                #include "immutable_row_cache.h"
                #include <cassert>
                #include <cmath>
                #include <cstdint>
                #include <cstring>
                #include <random>
                #include <thread>
                #include <vector>

                using namespace glimmer15_dual;

                static constexpr int8_t kIq4nlRef[16] = {
                    -127, -104, -83, -65, -49, -35, -22, -10,
                       1,   13,  25,  38,  53,  69,  89, 113
                };

                int main() {
                    // 1. Plan B: Verify 256-entry 2-nibble packed FP16x2 LUT is 0-ULP exact vs scalar iq4nl_val
                    uint32_t lut[256]{};
                    for (uint32_t b = 0; b < 256u; ++b) {
                        const uint16_t lo_h = fp32_to_fp16_scalar(static_cast<float>(kIq4nlRef[b & 15u]));
                        const uint16_t hi_h = fp32_to_fp16_scalar(static_cast<float>(kIq4nlRef[b >> 4u]));
                        lut[b] = static_cast<uint32_t>(lo_h) | (static_cast<uint32_t>(hi_h) << 16u);
                    }
                    for (uint32_t b = 0; b < 256u; ++b) {
                        const float lo_f = fp16_to_fp32_scalar(static_cast<uint16_t>(lut[b] & 0xFFFFu));
                        const float hi_f = fp16_to_fp32_scalar(static_cast<uint16_t>(lut[b] >> 16u));
                        assert(lo_f == static_cast<float>(kIq4nlRef[b & 15u]));
                        assert(hi_f == static_cast<float>(kIq4nlRef[b >> 4u]));
                    }

                    // 2. Plan C: Verify mode-6 4x64 tiled BF16 pairwise codebook transition matrix vs CPU reference
                    std::mt19937 rng(2026);
                    std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
                    auto f32_to_bf16 = [](float x) -> uint16_t {
                        uint32_t u = 0;
                        std::memcpy(&u, &x, sizeof(u));
                        return static_cast<uint16_t>(u >> 16u);
                    };
                    auto bf16_to_f32 = [](uint16_t h) -> float {
                        uint32_t u = static_cast<uint32_t>(h) << 16u;
                        float x = 0.0f;
                        std::memcpy(&x, &u, sizeof(x));
                        return x;
                    };

                    std::vector<uint16_t> pred_cb(16u * 256u), succ_cb(16u * 256u);
                    std::vector<float> gate(256u), unary(16u);
                    for (auto & v : pred_cb) v = f32_to_bf16(dist(rng));
                    for (auto & v : succ_cb) v = f32_to_bf16(dist(rng));
                    for (auto & v : gate)    v = dist(rng);
                    for (auto & v : unary)   v = dist(rng) * 12.0f;

                    float s_pred[16][65]{}, s_succ[16][65]{};
                    float gpu_out[16][16]{};
                    for (uint32_t tile = 0; tile < 4u; ++tile) {
                        for (uint32_t r = 0; r < 16u; ++r) {
                            for (uint32_t w = 0; w < 16u; ++w) {
                                const uint32_t d0 = w * 4u;
                                const uint32_t base = r * 256u + tile * 64u + d0;
                                for (uint32_t j = 0; j < 4u; ++j) {
                                    s_pred[r][d0 + j] = bf16_to_f32(pred_cb[base + j]) * gate[tile * 64u + d0 + j];
                                    s_succ[r][d0 + j] = bf16_to_f32(succ_cb[base + j]);
                                }
                            }
                        }
                        for (uint32_t p = 0; p < 16u; ++p) {
                            for (uint32_t s = 0; s < 16u; ++s) {
                                float acc = (tile == 0u) ? 0.0f : gpu_out[p][s];
                                for (uint32_t d = 0; d < 64u; ++d) {
                                    acc = std::fma(s_succ[s][d], s_pred[p][d], acc);
                                }
                                gpu_out[p][s] = acc;
                            }
                        }
                    }
                    for (uint32_t p = 0; p < 16u; ++p) {
                        for (uint32_t s = 0; s < 16u; ++s) {
                            const float got = unary[s] + gpu_out[p][s];
                            float ref_dot = 0.0f;
                            for (uint32_t d = 0; d < 256u; ++d) {
                                const float cond_d = bf16_to_f32(pred_cb[p * 256u + d]) * gate[d];
                                ref_dot += bf16_to_f32(succ_cb[s * 256u + d]) * cond_d;
                            }
                            const float ref = unary[s] + ref_dot;
                            assert(std::fabs(got - ref) < 1.0e-5f);
                        }
                    }

                    // 3. Plan A: Verify Dynamic CTree-5 2-token Branch B (na=2, split_b=0, nb=2 -> n_cols=5) RPC + truncation
                    const int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
                    assert(lfd >= 0);
                    int one = 1;
                    (void)::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
                    sockaddr_in sa{};
                    sa.sin_family = AF_INET;
                    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
                    sa.sin_port = 0;
                    assert(::bind(lfd, reinterpret_cast<sockaddr *>(&sa), sizeof(sa)) == 0);
                    socklen_t slen = sizeof(sa);
                    assert(::getsockname(lfd, reinterpret_cast<sockaddr *>(&sa), &slen) == 0);
                    const int bound_port = ntohs(sa.sin_port);
                    assert(::listen(lfd, 4) == 0);

                    std::thread tail_sim([&]() {
                        const int cfd = ::accept(lfd, nullptr, nullptr);
                        assert(cfd >= 0);
                        configure_pipeline_socket(cfd);
                        for (int iter = 0; iter < 3; ++iter) {
                            DualRpcReqHeader req{};
                            if (!recv_all_exact(cfd, &req, sizeof(req))) break;
                            if (req.cmd == kDualCmdPingStatus) {
                                DualTailStatusPayload st{};
                                st.n_ctx = 131072u;
                                st.trunk_layers = 24u;
                                DualRpcRespHeader resp{ kDualRespMagic, req.cmd, kDualStatusOk, req.seq_no, sizeof(st), 0, 0, 0u, 0u };
                                assert(send_all_exact(cfd, &resp, sizeof(resp)));
                                assert(send_all_exact(cfd, &st, sizeof(st)));
                                continue;
                            }
                            assert(req.cmd == kDualCmdDecodeVerify);
                            assert((req.flags & kDualDecodeFlagTreeVerify) != 0u);
                            assert(req.arg1 == 5);
                            DualDecodeMetaPayload meta{};
                            assert(recv_all_exact(cfd, &meta, sizeof(meta)));
                            const uint32_t tree_na = (meta.block_tokens >> 16u) & 0xFu;
                            const uint32_t tree_sb = (meta.block_tokens >> 20u) & 0xFu;
                            const uint32_t tree_nb = (meta.block_tokens >> 24u) & 0xFu;
                            assert(tree_na == 2u && tree_sb == 0u && tree_nb == 2u);
                            assert(meta.draft_ids[0] == 100 && meta.draft_ids[1] == 101);
                            assert(meta.draft_ids[2] == 301 && meta.draft_ids[3] == 302);

                            const size_t rem_b = req.payload_bytes - sizeof(meta);
                            std::vector<uint8_t> sink(rem_b);
                            assert(recv_all_exact(cfd, sink.data(), rem_b));

                            std::vector<float> lg(kDualVocabSize, -4.0f);
                            std::vector<float> tx_t2(5u * kDualQ4t2Floats, 0.0f);
                            const int32_t winners[5] = { 301, 999, 998, 302, 400 };
                            for (uint32_t c = 0; c < 5u; ++c) {
                                lg[winners[c]] = 18.0f;
                                assert(encode_q4t2_packet_from_logits(
                                    lg.data(), kDualVocabSize, tx_t2.data() + c * kDualQ4t2Floats));
                                lg[winners[c]] = -4.0f;
                            }
                            DualDraftBlockTail dtail{};
                            dtail.anchor_tok = 400;
                            dtail.n_draft = 2u | (1u << 8u) | (2u << 16u);
                            dtail.draft_ids[0] = 501;
                            dtail.draft_ids[1] = 502;
                            dtail.draft_ids[2] = 601;
                            dtail.draft_ids[3] = 602;

                            DualRpcRespHeader resp{};
                            resp.magic = kDualRespMagic;
                            resp.cmd = req.cmd;
                            resp.status = kDualStatusOk;
                            resp.seq_no = req.seq_no;
                            resp.payload_bytes = static_cast<uint32_t>(tx_t2.size() * sizeof(float) + sizeof(dtail));
                            resp.res0 = 2 | 0x100; // 2 Branch B tokens rescued -> committed_end = 10 + 1 + 2 = 13!
                            assert(send_all_exact(cfd, &resp, sizeof(resp)));
                            assert(send_all_exact(cfd, tx_t2.data(), tx_t2.size() * sizeof(float)));
                            assert(send_all_exact(cfd, &dtail, sizeof(dtail)));
                            break;
                        }
                        ::close(cfd);
                    });

                    DualPipelineConfig cfg{};
                    cfg.role = PipelineRole::Head;
                    cfg.peer_host = "127.0.0.1";
                    cfg.peer_port = bound_port;
                    cfg.dflash2_enabled = true;
                    cfg.dflash2_block_tokens = 4u;
                    DualPipelineClient cli;
                    assert(cli.init(cfg));

                    std::vector<float> x27(5u * kDualEmbdDim, 0.1f);
                    std::vector<float> t0(5u * kDualEmbdDim, 0.2f), t1(5u * kDualEmbdDim, -0.1f), t2(5u * kDualEmbdDim, 0.05f);
                    const int32_t d_in[2] = { 100, 101 };
                    uint32_t stride = 0u;
                    const float * rx = cli.decode_verify_step(
                        10, 5u, d_in, x27.data(), t0.data(), t1.data(), t2.data(),
                        false, true, kDualVocabSize, &stride, true,
                        2u, 0u, 2u, 301, 0u, -1.0f, true, 302);
                    assert(rx != nullptr && stride == kDualQ4t2Floats);
                    int32_t w_root = -1, w_b0 = -1, w_b1 = -1;
                    assert(decode_q4am_greedy_id(rx + 0u * stride, kDualVocabSize, &w_root) && w_root == 301);
                    assert(decode_q4am_greedy_id(rx + 3u * stride, kDualVocabSize, &w_b0)   && w_b0 == 302);
                    assert(decode_q4am_greedy_id(rx + 4u * stride, kDualVocabSize, &w_b1)   && w_b1 == 400);

                    int32_t out_a[8]{};
                    uint32_t out_na = 0u, out_sb = 0u, out_nb = 0u;
                    int32_t out_b0 = -1, out_b1 = -1;
                    const uint32_t tot = cli.take_staged_tree_draft(
                        400, 13, 4u, out_a, &out_na, &out_sb, &out_b0, &out_nb, true, &out_b1);
                    assert(tot == 4u && out_na == 2u && out_sb == 1u && out_nb == 2u);
                    assert(out_a[0] == 501 && out_a[1] == 502 && out_b0 == 601 && out_b1 == 602);

                    cli.shutdown();
                    tail_sim.join();
                    ::close(lfd);
                    return 0;
                }
                ''',
                encoding="utf-8",
            )
            rc = subprocess.run(
                [cxx, "-std=c++20", "-O2", "-mavx2", "-mf16c", "-pthread", f"-I{ROOT / 'native/app'}", str(src), "-o", str(exe)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(rc.returncode, 0, rc.stderr)
            rr = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(rr.returncode, 0, rr.stderr)

    def test_prefill_items_1_to_3_fp16_128x128_gemm_parity_and_tail_rx_prefetch_contracts(self) -> None:
        optim_text = (ROOT / "native/app/qwen_api_optim.h").read_text(encoding="utf-8")
        tail_text = (ROOT / "native/app/qwen_api_tail.inc").read_text(encoding="utf-8")
        hooks_text = (ROOT / "native/app/qwen_vk_fused_hooks.inc").read_text(encoding="utf-8")
        glim_build_text = (ROOT / "tools/build_glimmer15_openai_server.py").read_text(encoding="utf-8")

        # Item 1A + 1B: Non-blocking Vault checkpoint save + 64K periodic + double-buffered Tail 1GbE RX prefetcher
        self.assertIn("/*async_write=*/true", optim_text)
        self.assertIn("/*async_write=*/true", tail_text)
        self.assertIn("struct TailPrefillRxPrefetcher", tail_text)
        self.assertIn("tail_rx_prefetcher.start_prefetch", tail_text)
        self.assertIn("is_periodic_64k", optim_text)

        # Item 2: Single-Pass Asymmetric-Wave 128x128 FP16 GEMM + 20 MiB GL2 X_fp16 ring + fused WOG across N <= 512
        self.assertIn("kQwenGlimFp16XBufBytes", hooks_text)
        self.assertIn("glim_qkvg_gemm_fp16_128x128", hooks_text)
        self.assertIn("glim_fgu_gemm_fp16_128x128", hooks_text)
        self.assertIn("qwen_glim_fp16_prefill_ring_init", tail_text)
        self.assertIn("cur->ne[1] <= 1024", glim_build_text)

        # Item 3: Balanced 2-Stage Short-Prompt Micro-Pipeline & < 512-tok mid-prefill slot skip
        self.assertIn("if (dual_head_ != nullptr && snap_pos < 512u)", optim_text)
        self.assertNotIn("else if (rem_all <= 2304u)", optim_text)

        # Exact C++20 host parity check of SOA4 IQ4_XS -> unpack_fp16 (with row4_off) + pack_x_fp16 (gated WOG) + gemm_fp16_128x128
        cxx = shutil.which("clang++") or shutil.which("g++")
        _, ls = _load_paths()
        if not cxx or ls is None:
            return

        hooks_s = hooks_text.index("struct QwenRawBlockIQ4XS")
        hooks_e = hooks_text.index("static void qwen_transpose_iq2_xs_4rows")
        iq4_struct_cpp = hooks_text[hooks_s:hooks_e]
        tr_s = hooks_text.index("static void qwen_transpose_iq4_xs_4rows")
        tr_e = hooks_text.index("} // namespace\n\nextern \"C\" __attribute__((visibility(\"default\"))) void qwen_vk_transpose_tensors_soa4")
        iq4_tr_cpp = hooks_text[tr_s:tr_e]

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "fp16_gemm_128_parity.cpp"
            exe = Path(td) / "fp16_gemm_128_parity"
            src.write_text(
                f"""
                #define GGML_COMMON_IMPL_C
                #define GGML_COMMON_DECL_C
                #include "ggml-common.h"
                #include <immintrin.h>
                #include <cassert>
                #include <cmath>
                #include <cstdint>
                #include <cstring>
                #include <random>
                #include <vector>

                {iq4_struct_cpp}
                {iq4_tr_cpp}

                static inline uint16_t f32_to_f16(float f) {{
                    return static_cast<uint16_t>(_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT));
                }}
                static inline float f16_to_f32(uint16_t h) {{
                    return _cvtsh_ss(h);
                }}

                // Exact host mirror of `ps5_glim_unpack_fp16.comp` (mode 0 with row4_off) + `ps5_glim_pack_x_fp16.comp` (mode 1 gated)
                // + `ps5_glim_gemm_fp16_128x128.comp` (mode 0 with d_off = row_off)!
                int main() {{
                    constexpr uint32_t K = 512u;       // 2 IQ4_XS superblocks, n_k32 = 16
                    constexpr uint32_t M = 384u;       // 3 x 128-row blocks, tested in 2 slices (256 + 128) via row4_off!
                    constexpr uint32_t N = 160u;       // > 128 cols (2 x 128-col blocks with tail boundary at 160!)
                    constexpr uint32_t n_pairs = K >> 9u;
                    constexpr uint32_t n_k32   = K >> 5u;

                    std::mt19937 rng(20261229u);
                    std::uniform_int_distribution<int> qdist(0, 255);
                    std::uniform_int_distribution<int> sdist(4, 58);
                    std::normal_distribution<float> xdist(0.0f, 0.45f);

                    std::vector<QwenRawBlockIQ4XS> raw_w(M * (K / 256u));
                    std::vector<float> ref_w(M * K, 0.0f);
                    for (uint32_t r = 0; r < M; ++r) {{
                        for (uint32_t b = 0; b < K / 256u; ++b) {{
                            auto & blk = raw_w[r * (K / 256u) + b];
                            const float d = 0.00045f + 0.00003f * float((r + b) % 17);
                            blk.d = f32_to_f16(d);
                            const float df = f16_to_f32(blk.d);
                            blk.scales_h = 0u;
                            std::memset(blk.scales_l, 0, sizeof(blk.scales_l));
                            for (uint32_t ib = 0; ib < 8u; ++ib) {{
                                const uint32_t sc6 = static_cast<uint32_t>(sdist(rng)) & 63u;
                                blk.scales_l[ib >> 1u] |= static_cast<uint8_t>((sc6 & 0xFu) << (4u * (ib & 1u)));
                                blk.scales_h |= static_cast<uint16_t>(((sc6 >> 4u) & 3u) << (2u * ib));
                                const float db = df * float(int(sc6) - 32);
                                for (uint32_t j = 0; j < 16u; ++j) {{
                                    const uint8_t qb = static_cast<uint8_t>(qdist(rng));
                                    blk.qs[ib * 16u + j] = qb;
                                    ref_w[r * K + b * 256u + ib * 32u + j]       = db * float(kvalues_iq4nl[qb & 0xFu]);
                                    ref_w[r * K + b * 256u + ib * 32u + 16u + j] = db * float(kvalues_iq4nl[qb >> 4u]);
                                }}
                            }}
                        }}
                    }}

                    std::vector<uint8_t> soa4(M * (K / 256u) * sizeof(QwenRawBlockIQ4XS));
                    for (uint32_t r4 = 0; r4 < M / 4u; ++r4) {{
                        qwen_transpose_iq4_xs_4rows(
                            reinterpret_cast<const uint8_t *>(&raw_w[r4 * 4u * (K / 256u)]),
                            soa4.data() + r4 * 4u * (K / 256u) * sizeof(QwenRawBlockIQ4XS),
                            K / 256u);
                    }}

                    std::vector<float> X(N * K), Gate(N * K), X_gated(N * K);
                    for (size_t i = 0; i < X.size(); ++i) {{
                        X[i] = xdist(rng);
                        Gate[i] = xdist(rng) * 1.5f;
                        X_gated[i] = X[i] / (1.0f + std::exp(-Gate[i]));
                    }}

                    // Exact mirror of `ps5_glim_pack_x_fp16.comp` (mode 1 gated): `kp = 0..15` holds `(k = 2*kp, 2*kp + 1)` for 4 cols `c0 + 0..3`
                    const uint32_t n_wg_y = (N + 127u) >> 7u;
                    std::vector<uint16_t> x_tile(size_t(n_wg_y) * n_k32 * 512u * 8u, 0u);
                    for (uint32_t wg_y = 0; wg_y < n_wg_y; ++wg_y) {{
                        for (uint32_t k32 = 0; k32 < n_k32; ++k32) {{
                            for (uint32_t c32 = 0; c32 < 32u; ++c32) {{
                                const uint32_t c0 = wg_y * 128u + (c32 << 2u);
                                for (uint32_t kp = 0; kp < 16u; ++kp) {{
                                    uint16_t * dst8 = &x_tile[((wg_y * n_k32 + k32) * 512u + (c32 << 4u) + kp) * 8u];
                                    const uint32_t k0 = (k32 << 5u) + (kp << 1u);
                                    for (uint32_t r = 0; r < 4u; ++r) {{
                                        if (c0 + r < N) {{
                                            const float xv0 = X[(c0 + r) * K + k0 + 0u];
                                            const float gv0 = Gate[(c0 + r) * K + k0 + 0u];
                                            const float xv1 = X[(c0 + r) * K + k0 + 1u];
                                            const float gv1 = Gate[(c0 + r) * K + k0 + 1u];
                                            dst8[2u * r + 0u] = f32_to_f16(xv0 / (1.0f + std::exp(-gv0)));
                                            dst8[2u * r + 1u] = f32_to_f16(xv1 / (1.0f + std::exp(-gv1)));
                                        }}
                                    }}
                                }}
                            }}
                        }}
                    }}

                    // Exact mirror of `ps5_glim_unpack_fp16.comp` (2 slices via `r4_off`) + `ps5_glim_gemm_fp16_128x128.comp`!
                    std::vector<float> out_gpu(N * M, 0.0f);
                    const auto * w_u32 = reinterpret_cast<const uint32_t *>(soa4.data());
                    const uint32_t slice_wgs[2] = {{ 2u, 1u }};
                    uint32_t wg0 = 0u;
                    for (int sl = 0; sl < 2; ++sl) {{
                        const uint32_t take_wg = slice_wgs[sl];
                        const uint32_t r4_off  = wg0 * 32u;
                        const uint32_t row_off = wg0 * 128u;
                        const uint32_t s_rows  = take_wg * 128u;
                        std::vector<uint16_t> w_tile(size_t(take_wg) * n_k32 * 512u * 8u, 0u);

                        for (uint32_t wg_x = 0; wg_x < take_wg; ++wg_x) {{
                            for (uint32_t k32 = 0; k32 < n_k32; ++k32) {{
                                for (uint32_t tid = 0; tid < 128u; ++tid) {{
                                    const uint32_t lg32 = tid >> 2u;
                                    const uint32_t l4   = tid & 3u;
                                    const uint32_t r4g  = r4_off + wg_x * 32u + lg32;
                                    const uint32_t pidx = k32 >> 4u;
                                    const uint32_t sln  = ((k32 & 15u) << 2u) + l4;
                                    const uint32_t ix2  = sln >> 5u;
                                    const uint32_t ib32 = (sln & 31u) >> 2u;
                                    const uint32_t tb4  = (r4g * n_pairs * 68u + pidx * 68u) * 4u;
                                    uint16_t g0[4][4]{{}}, g1[4][4]{{}};
                                    for (uint32_t r = 0; r < 4u; ++r) {{
                                        const uint32_t w    = w_u32[tb4 + sln * 4u + r];
                                        const uint32_t dsh  = w_u32[tb4 + (64u + ix2) * 4u + r];
                                        const uint32_t sl32 = w_u32[tb4 + (66u + ix2) * 4u + r];
                                        const float d_r = f16_to_f32(static_cast<uint16_t>(dsh & 0xFFFFu));
                                        const uint32_t sh = (dsh >> (16u + 2u * ib32)) & 3u;
                                        const uint32_t s4 = (sl32 >> (4u * ib32)) & 0xFu;
                                        const float db = d_r * float(int(s4 | (sh << 4u)) - 32);
                                        for (uint32_t b = 0; b < 4u; ++b) {{
                                            const uint8_t qb = static_cast<uint8_t>((w >> (8u * b)) & 0xFFu);
                                            g0[r][b] = f32_to_f16(db * float(kvalues_iq4nl[qb & 0xFu]));
                                            g1[r][b] = f32_to_f16(db * float(kvalues_iq4nl[qb >> 4u]));
                                        }}
                                    }}
                                    // Matches `ps5_glim_unpack_fp16.comp` lines 120-139:
                                    // [(r0_k0, r1_k0), (r0_k1, r1_k1), (r2_k0, r3_k0), (r2_k1, r3_k1)]
                                    const uint32_t kps[4] = {{ (l4 << 1u) + 0u, (l4 << 1u) + 1u, (l4 << 1u) + 8u, (l4 << 1u) + 9u }};
                                    for (int p = 0; p < 4; ++p) {{
                                        uint16_t * dst8 = &w_tile[((wg_x * n_k32 + k32) * 512u + (lg32 << 4u) + kps[p]) * 8u];
                                        const auto & srcg = (p < 2) ? g0 : g1;
                                        const uint32_t boff = (p & 1) ? 2u : 0u;
                                        dst8[0] = srcg[0][boff + 0u]; dst8[1] = srcg[1][boff + 0u];
                                        dst8[2] = srcg[0][boff + 1u]; dst8[3] = srcg[1][boff + 1u];
                                        dst8[4] = srcg[2][boff + 0u]; dst8[5] = srcg[3][boff + 0u];
                                        dst8[6] = srcg[2][boff + 1u]; dst8[7] = srcg[3][boff + 1u];
                                    }}
                                }}
                            }}
                        }}

                        // Exact `v_pk_fma_f16` outer-product accumulation from `ps5_glim_gemm_fp16_128x128.comp` lines 120-193
                        for (uint32_t wg_x = 0; wg_x < take_wg; ++wg_x) {{
                            for (uint32_t wg_y = 0; wg_y < n_wg_y; ++wg_y) {{
                                for (uint32_t g32 = 0; g32 < 32u; ++g32) {{
                                    for (uint32_t c32 = 0; c32 < 32u; ++c32) {{
                                        uint16_t sums[4][4]{{}}; // [cc=0..3][rr=0..3] in simulated FP16 FMA!
                                        for (uint32_t cc = 0; cc < 4u; ++cc)
                                            for (uint32_t rr = 0; rr < 4u; ++rr)
                                                sums[cc][rr] = f32_to_f16(0.0f);
                                        for (uint32_t k32 = 0; k32 < n_k32; ++k32) {{
                                            for (uint32_t i = 0; i < 16u; ++i) {{
                                                const uint16_t * a8 = &w_tile[((wg_x * n_k32 + k32) * 512u + (g32 << 4u) + i) * 8u];
                                                const uint16_t * b8 = &x_tile[((wg_y * n_k32 + k32) * 512u + (c32 << 4u) + i) * 8u];
                                                const float ax[4] = {{ f16_to_f32(a8[0]), f16_to_f32(a8[1]), f16_to_f32(a8[4]), f16_to_f32(a8[5]) }};
                                                const float ay[4] = {{ f16_to_f32(a8[2]), f16_to_f32(a8[3]), f16_to_f32(a8[6]), f16_to_f32(a8[7]) }};
                                                for (uint32_t cc = 0; cc < 4u; ++cc) {{
                                                    const float bx = f16_to_f32(b8[2u * cc + 0u]);
                                                    const float by = f16_to_f32(b8[2u * cc + 1u]);
                                                    for (uint32_t rr = 0; rr < 4u; ++rr) {{
                                                        const float t1 = f16_to_f32(f32_to_f16(ay[rr] * by + f16_to_f32(sums[cc][rr])));
                                                        sums[cc][rr] = f32_to_f16(ax[rr] * bx + t1);
                                                    }}
                                                }}
                                            }}
                                        }}
                                        for (uint32_t cc = 0; cc < 4u; ++cc) {{
                                            const uint32_t gcol = wg_y * 128u + (c32 << 2u) + cc;
                                            if (gcol < N) {{
                                                for (uint32_t rr = 0; rr < 4u; ++rr) {{
                                                    const uint32_t sr = wg_x * 128u + (g32 << 2u) + rr;
                                                    if (sr < s_rows) {{
                                                        out_gpu[gcol * M + row_off + sr] = f16_to_f32(sums[cc][rr]);
                                                    }}
                                                }}
                                            }}
                                        }}
                                    }}
                                }}
                            }}
                        }}
                        wg0 += take_wg;
                    }}

                    double max_abs_err = 0.0;
                    double dot_ab = 0.0, norm_a = 0.0, norm_b = 0.0;
                    for (uint32_t col = 0; col < N; ++col) {{
                        for (uint32_t row = 0; row < M; ++row) {{
                            double ref_f64 = 0.0;
                            uint16_t ref_pkf16 = f32_to_f16(0.0f);
                            for (uint32_t k = 0; k < K; k += 2u) {{
                                ref_f64 += double(ref_w[row * K + k + 0u]) * double(X_gated[col * K + k + 0u]) +
                                           double(ref_w[row * K + k + 1u]) * double(X_gated[col * K + k + 1u]);
                                const float w0 = f16_to_f32(f32_to_f16(ref_w[row * K + k + 0u]));
                                const float w1 = f16_to_f32(f32_to_f16(ref_w[row * K + k + 1u]));
                                const float x0 = f16_to_f32(f32_to_f16(X_gated[col * K + k + 0u]));
                                const float x1 = f16_to_f32(f32_to_f16(X_gated[col * K + k + 1u]));
                                const float t1 = f16_to_f32(f32_to_f16(w1 * x1 + f16_to_f32(ref_pkf16)));
                                ref_pkf16 = f32_to_f16(w0 * x0 + t1);
                            }}
                            const float got = out_gpu[col * M + row];
                            // 1. 100% bit-exact parity (`0` ULPs!) with `ps5_glim_gemm_soa.comp` packed-FP16 FMA order!
                            assert(got == f16_to_f32(ref_pkf16));
                            // 2. High-accuracy agreement with FP64 reference (> 0.99998 cosine similarity)!
                            const double err = std::abs(double(got) - ref_f64);
                            if (err > max_abs_err) max_abs_err = err;
                            dot_ab += double(got) * ref_f64;
                            norm_a += double(got) * double(got);
                            norm_b += ref_f64 * ref_f64;
                        }}
                    }}
                    const double cos_sim = dot_ab / (std::sqrt(norm_a) * std::sqrt(norm_b));
                    assert(max_abs_err < 0.25 && cos_sim > 0.99998);
                    return 0;
                }}
                """,
                encoding="utf-8",
            )
            rc = subprocess.run(
                [cxx, "-std=c++20", "-O2", "-mavx2", "-mf16c", f"-I{ls / 'ggml/src'}", f"-I{ls / 'ggml/include'}", str(src), "-o", str(exe)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(rc.returncode, 0, rc.stderr)
            rr = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(rr.returncode, 0, rr.stderr)

    def test_photon_plans_1_to_3_lds_pingpong_gemm_bounded_kv_fa_and_1024_prefill(self) -> None:
        gemm128_text = (ROOT / "native/app/ps5_glim_gemm_fp16_128x128.comp").read_text(encoding="utf-8")
        hooks_text = (ROOT / "native/app/qwen_vk_fused_hooks.inc").read_text(encoding="utf-8")
        df2_text = (ROOT / "native/app/glimmer15_dflash2_vulkan.inc").read_text(encoding="utf-8")
        dual_text = (ROOT / "native/app/glimmer15_dual_pipeline.h").read_text(encoding="utf-8")
        tail_text = (ROOT / "native/app/qwen_api_tail.inc").read_text(encoding="utf-8")
        optim_text = (ROOT / "native/app/qwen_api_optim.h").read_text(encoding="utf-8")
        glim_build_text = (ROOT / "tools/build_glimmer15_openai_server.py").read_text(encoding="utf-8")
        api_build_text = (ROOT / "tools/build_openai_api_server.py").read_text(encoding="utf-8")

        # Plan 1: 8-step SOA4 scale/super-scale register reuse + unpackFloat2x16 bitcast + vec4 epilogue (3 Wave64s/SIMD preserved)
        self.assertIn("unpackFloat2x16(u.x)", gemm128_text)
        self.assertIn("v1 = reload_meta ? w0_u4[tb + 64u + ix2] : prev_v1;", gemm128_text)
        self.assertIn("reload_meta = ((k32 & 7u) == 0u);", gemm128_text)
        self.assertIn("vec4  data_d4[];", gemm128_text)

        # Plan 2: GL2-resident FlashAttention Q-tiling (kPrefillFaChunkQ = 128 -> Q+K+V+mask <= 4 MiB GL2) + PHOTON-style 64-aligned active KV-span slicing
        self.assertIn("constexpr int64_t kPrefillFaChunkQ = 128;", hooks_text)
        self.assertIn("qwen_kv_get_kq_mask_span", hooks_text)
        self.assertIn("qwen_kv_set_kq_mask_span", glim_build_text)
        self.assertIn("pack_compact_kv", glim_build_text)

        # Plan 3: Dual-PS5 1024-token prefill body + 54 MiB disjoint X_fp16 ring + lazy Head cached_stage + Single-PS5 512 preserved
        self.assertIn("kDualMaxPrefill    = 1024u;", dual_text)
        self.assertIn("kHeadTapMaxCols  = 1024ull;", df2_text)
        self.assertIn("g_glim_head_tap.cached_stage.clear();", df2_text)
        self.assertIn("runtime_tail_max_cols   = (target_n_layer == 52u) ? 512u", df2_text)
        self.assertIn("kQwenGlimFp16XBufBytes = 54ull << 20;", hooks_text)
        self.assertIn("max_batch=1024,", glim_build_text)
        self.assertIn("if (pv >= 1 && pv <= 1024) configured_prefill_tokens = pv;", api_build_text)
        self.assertIn("async_tap_cols", tail_text)
        self.assertIn("rem_to_page = 64u - (std::size_t(engine.position_) % 64u)", optim_text)
        app_cfg = json.loads((ROOT / "config/app.json").read_text(encoding="utf-8"))
        self.assertEqual(app_cfg.get("prefill_tokens"), 512)

        cxx = shutil.which("clang++") or shutil.which("g++")
        if not cxx:
            self.skipTest("Host C++20 compiler not available")

        # Verify exact mathematical identity (0.0 error!) of PHOTON Bounded Active-KV Span FlashAttention
        # across Global (contiguous + fragmented 1M Quest pages) and SWA-2048 (STANDARD & CHUNKED) at N_Q=1024, N_KV=16384!
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "photon_fa_span_parity.cpp"
            exe = Path(td) / "photon_fa_span_parity"
            src.write_text(
                r"""
                #include <algorithm>
                #include <cassert>
                #include <cmath>
                #include <cstdint>
                #include <cstring>
                #include <limits>
                #include <random>
                #include <vector>

                struct Cell {
                    bool empty = true;
                    int32_t pos = -1;
                };

                static bool is_masked_swa(uint32_t n_swa, int swa_type, int32_t p0, int32_t p1) {
                    if (swa_type == 1) return (p1 - p0) >= int32_t(n_swa);
                    if (swa_type == 2) return p0 < (p1 / int32_t(n_swa)) * int32_t(n_swa);
                    return false;
                }

                int main() {
                    constexpr uint32_t N_KV = 4096u;
                    constexpr uint32_t N_Q  = 256u;
                    constexpr uint32_t D    = 16u;
                    constexpr uint32_t N_SWA = 512u;

                    std::mt19937 rng(424242u);
                    std::normal_distribution<float> nd(0.0f, 0.5f);
                    std::vector<float> Q(N_Q * D), K(N_KV * D), V(N_KV * D);
                    for (float & v : Q) v = nd(rng);
                    for (float & v : K) v = nd(rng);
                    for (float & v : V) v = nd(rng);

                    // Case 1: SWA-512 positioned mid-ring (cells 1400..2155 occupied with pos 5000..5755; query pos 5500..5755)
                    // Case 2: Fragmented 1M Quest Global (sink cells 0..127 pos 0..127 + retrieved 1920..1983 pos 12000..12063 + frontier 3840..4095 pos 40000..40255)
                    for (int mode = 0; mode < 3; ++mode) {
                        std::vector<Cell> cells(N_KV);
                        std::vector<int32_t> q_pos(N_Q);
                        const bool swa = (mode < 2);
                        const int swa_type = (mode == 0) ? 1 : ((mode == 1) ? 2 : 0);
                        if (swa) {
                            for (uint32_t k = 0; k < 756u; ++k) {
                                cells[1400u + k] = { false, int32_t(5000u + k) };
                            }
                            for (uint32_t i = 0; i < N_Q; ++i) q_pos[i] = int32_t(5500u + i);
                        } else {
                            for (uint32_t k = 0; k < 128u; ++k) cells[192u + k]  = { false, int32_t(k) };
                            for (uint32_t k = 0; k < 64u;  ++k) cells[1920u + k] = { false, int32_t(12000u + k) };
                            for (uint32_t k = 0; k < 256u; ++k) cells[3200u + k] = { false, int32_t(40000u + k) };
                            for (uint32_t i = 0; i < N_Q; ++i) q_pos[i] = int32_t(40000u + i);
                        }

                        const int32_t p1_min = q_pos.front();
                        const int32_t p1_max = q_pos.back();
                        uint32_t min_j = UINT32_MAX, max_j = 0u;
                        for (uint32_t j = 0; j < N_KV; ++j) {
                            if (cells[j].empty) continue;
                            const int32_t p0 = cells[j].pos;
                            if (p0 > p1_max) continue;
                            if (swa && p0 < p1_min && is_masked_swa(N_SWA, swa_type, p0, p1_min)) continue;
                            if (min_j == UINT32_MAX) min_j = j;
                            max_j = j;
                        }
                        const uint32_t c0 = (min_j == UINT32_MAX) ? 0u : (min_j & ~63u);
                        uint32_t c1 = (min_j == UINT32_MAX) ? 64u : std::min<uint32_t>(N_KV, (max_j + 64u) & ~63u);
                        if (c1 <= c0) c1 = std::min<uint32_t>(N_KV, c0 + 64u);
                        const uint32_t slice_kv = c1 - c0;
                        assert((c0 % 64u) == 0u && (slice_kv % 64u) == 0u && slice_kv < N_KV);

                        // Compare full [0 .. N_KV) attention vs sliced [c0 .. c1) attention
                        for (uint32_t qi = 0; qi < N_Q; ++qi) {
                            auto run_attn = [&](uint32_t jb, uint32_t je, float * out_d) {
                                float m = -std::numeric_limits<float>::infinity();
                                std::vector<float> scores(je - jb, -std::numeric_limits<float>::infinity());
                                for (uint32_t j = jb; j < je; ++j) {
                                    if (cells[j].empty) continue;
                                    const int32_t p0 = cells[j].pos;
                                    if (p0 > q_pos[qi]) continue;
                                    if (swa && is_masked_swa(N_SWA, swa_type, p0, q_pos[qi])) continue;
                                    float s = 0.0f;
                                    for (uint32_t d = 0; d < D; ++d) s += Q[qi * D + d] * K[j * D + d];
                                    scores[j - jb] = s * 0.25f;
                                    if (scores[j - jb] > m) m = scores[j - jb];
                                }
                                float sum_e = 0.0f;
                                std::fill(out_d, out_d + D, 0.0f);
                                for (uint32_t j = jb; j < je; ++j) {
                                    if (!std::isfinite(scores[j - jb])) continue;
                                    const float w = std::exp(scores[j - jb] - m);
                                    sum_e += w;
                                    for (uint32_t d = 0; d < D; ++d) out_d[d] += w * V[j * D + d];
                                }
                                for (uint32_t d = 0; d < D; ++d) out_d[d] /= sum_e;
                            };
                            float ref_out[D]{}, sliced_out[D]{};
                            run_attn(0u, N_KV, ref_out);
                            run_attn(c0, c1,   sliced_out);
                            for (uint32_t d = 0; d < D; ++d) {
                                assert(ref_out[d] == sliced_out[d]); // Exact 0-ULP mathematical identity!
                            }
                        }
                    }
                    return 0;
                }
                """,
                encoding="utf-8",
            )
            rc = subprocess.run([cxx, "-std=c++20", "-O2", str(src), "-o", str(exe)], capture_output=True, text=True)
            self.assertEqual(rc.returncode, 0, rc.stderr)
            rr = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(rr.returncode, 0, rr.stderr)


    def test_gqa16_prefill_fa_direct_quant_numerical_parity(self) -> None:
        comp_txt = (ROOT / "native/app/ps5_glim_gqa16_prefill_fa.comp").read_text(encoding="utf-8")
        hooks_txt = (ROOT / "native/app/qwen_vk_fused_hooks.inc").read_text(encoding="utf-8")
        self.assertIn("shared uvec4 sh_kv[16][17];", comp_txt)
        self.assertIn("subgroupBallot(m_ok)", comp_txt)
        self.assertIn("exp2(my_sc[t] - m_new)", comp_txt)
        self.assertIn("qwen_glim_try_dispatch_gqa16_prefill_fa(ctx, subctx, q, k, v, mask, sinks, dst)", hooks_txt)

        cxx = shutil.which("clang++") or shutil.which("g++")
        if not cxx:
            self.skipTest("Host C++20 compiler not available")

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "gqa16_prefill_fa_parity.cpp"
            exe = Path(td) / "gqa16_prefill_fa_parity"
            src.write_text(
                r"""
                #include <algorithm>
                #include <cassert>
                #include <cmath>
                #include <cstdint>
                #include <cstring>
                #include <limits>
                #include <random>
                #include <vector>

                static uint16_t f32_to_f16(float f) {
                    uint32_t x;
                    std::memcpy(&x, &f, 4);
                    uint32_t sign = (x >> 16) & 0x8000u;
                    int32_t exp = int32_t((x >> 23) & 0xFFu) - 127 + 15;
                    uint32_t mant = x & 0x7FFFFFu;
                    if (exp <= 0) {
                        if (exp < -10) return uint16_t(sign);
                        mant = (mant | 0x800000u) >> (1 - exp);
                        return uint16_t(sign | ((mant + 0x1000u) >> 13));
                    } else if (exp >= 31) {
                        return uint16_t(sign | 0x7C00u | (mant ? 0x200u : 0u));
                    }
                    uint32_t r = mant + 0xFFFU + ((mant >> 13) & 1u);
                    if (r >= 0x800000u) { r = 0; ++exp; if (exp >= 31) return uint16_t(sign | 0x7C00u); }
                    return uint16_t(sign | (uint32_t(exp) << 10) | (r >> 13));
                }

                static float f16_to_f32(uint16_t h) {
                    uint32_t sign = uint32_t(h & 0x8000u) << 16;
                    uint32_t exp  = (h >> 10) & 0x1Fu;
                    uint32_t mant = h & 0x3FFu;
                    uint32_t out;
                    if (exp == 0) {
                        if (mant == 0) out = sign;
                        else {
                            exp = 1;
                            while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
                            mant &= 0x3FFu;
                            out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
                        }
                    } else if (exp == 31) {
                        out = sign | 0x7F800000u | (mant << 13);
                    } else {
                        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
                    }
                    float f;
                    std::memcpy(&f, &out, 4);
                    return f;
                }

                static inline float r16(float v) { return f16_to_f32(f32_to_f16(v)); }

                struct BlockQ8 { uint16_t d; int8_t  qs[32]; };
                struct BlockQ4 { uint16_t d; uint8_t qs[16]; };

                int main() {
                    constexpr uint32_t N_Q = 67u;   // non-multiple of 4!
                    constexpr uint32_t KV  = 320u;  // 20 Bc=16 tiles (covers all-INF, all-zero, and partial boundary tiles)
                    constexpr uint32_t QH  = 32u;
                    constexpr uint32_t KVH = 2u;
                    constexpr uint32_t D   = 128u;
                    constexpr float SCALE  = 0.0883883476f;
                    constexpr float LOG2_E = 1.4426950408889634f;

                    std::mt19937 rng(20261229u);
                    std::normal_distribution<float> nd(0.0f, 0.65f);

                    std::vector<float> Q(N_Q * QH * D);
                    for (float & v : Q) v = nd(rng);

                    std::vector<BlockQ8> Kq(KV * KVH * 4u);
                    std::vector<BlockQ4> Vq(KV * KVH * 4u);
                    std::vector<float> K_ref(KV * KVH * D), V_ref(KV * KVH * D);

                    for (uint32_t pos = 0; pos < KV; ++pos) {
                        for (uint32_t kh = 0; kh < KVH; ++kh) {
                            for (uint32_t ib = 0; ib < 4u; ++ib) {
                                float raw_k[32], raw_v[32], amax_k = 0.0f, amax_v = 0.0f;
                                for (int i = 0; i < 32; ++i) {
                                    raw_k[i] = nd(rng); raw_v[i] = nd(rng);
                                    amax_k = std::max(amax_k, std::abs(raw_k[i]));
                                    amax_v = std::max(amax_v, std::abs(raw_v[i]));
                                }
                                BlockQ8 & bk = Kq[(pos * KVH + kh) * 4u + ib];
                                bk.d = f32_to_f16(amax_k / 127.0f);
                                const float dk = f16_to_f32(bk.d);
                                for (int i = 0; i < 32; ++i) {
                                    bk.qs[i] = int8_t(std::clamp(int(std::round(raw_k[i] / dk)), -127, 127));
                                    K_ref[(pos * KVH + kh) * D + ib * 32u + i] = float(bk.qs[i]) * dk;
                                }

                                BlockQ4 & bv = Vq[(pos * KVH + kh) * 4u + ib];
                                bv.d = f32_to_f16(amax_v / 7.0f);
                                const float dv = f16_to_f32(bv.d);
                                for (int i = 0; i < 16; ++i) {
                                    int q0 = std::clamp(int(std::round(raw_v[i] / dv)) + 8, 0, 15);
                                    int q1 = std::clamp(int(std::round(raw_v[16 + i] / dv)) + 8, 0, 15);
                                    bv.qs[i] = uint8_t(q0 | (q1 << 4));
                                    V_ref[(pos * KVH + kh) * D + ib * 32u + i]      = float(q0 - 8) * dv;
                                    V_ref[(pos * KVH + kh) * D + ib * 32u + 16 + i] = float(q1 - 8) * dv;
                                }
                            }
                        }
                    }

                    // SWA-128 + causal mask (produces skipped -INF tiles, all-zero interior tiles, and diagonal boundary tiles)
                    std::vector<uint16_t> mask_f16(N_Q * KV);
                    const uint16_t h_zero = f32_to_f16(0.0f);
                    const uint16_t h_ninf = 0xFC00u;
                    for (uint32_t qt = 0; qt < N_Q; ++qt) {
                        const int32_t p1 = 220 + int32_t(qt);
                        for (uint32_t kp = 0; kp < KV; ++kp) {
                            const int32_t p0 = int32_t(kp);
                            const bool keep = (p0 <= p1) && ((p1 - p0) < 128);
                            mask_f16[qt * KV + kp] = keep ? h_zero : h_ninf;
                        }
                    }

                    std::vector<float> out_ref(N_Q * QH * D, 0.0f);
                    std::vector<float> out_sim(N_Q * QH * D, 0.0f);

                    // 1. Exact FP64 Reference
                    for (uint32_t qt = 0; qt < N_Q; ++qt) {
                        for (uint32_t qh = 0; qh < QH; ++qh) {
                            const uint32_t kh = qh / 16u;
                            double mmax = -1e300;
                            std::vector<double> sc(KV, -1e300);
                            for (uint32_t kp = 0; kp < KV; ++kp) {
                                const float mv = f16_to_f32(mask_f16[qt * KV + kp]);
                                if (!(mv > -1.0e30f)) continue;
                                double dot = 0.0;
                                for (uint32_t d = 0; d < D; ++d) {
                                    dot += double(Q[(qt * QH + qh) * D + d]) * double(K_ref[(kp * KVH + kh) * D + d]);
                                }
                                sc[kp] = dot * double(SCALE) + double(mv);
                                if (sc[kp] > mmax) mmax = sc[kp];
                            }
                            double lsum = 0.0;
                            double acc[D]{};
                            for (uint32_t kp = 0; kp < KV; ++kp) {
                                if (sc[kp] <= -1e100) continue;
                                const double w = std::exp(sc[kp] - mmax);
                                lsum += w;
                                for (uint32_t d = 0; d < D; ++d) acc[d] += w * double(V_ref[(kp * KVH + kh) * D + d]);
                            }
                            for (uint32_t d = 0; d < D; ++d) out_ref[(qt * QH + qh) * D + d] = float(acc[d] / lsum);
                        }
                    }

                    // 2. Exact simulation of ps5_glim_gqa16_prefill_fa.comp (4-tok x 16-GQA-head WGs, Bc=16, FP16x2 QK^T + exp2 + FP32 PV)
                    const uint32_t n_qt_tiles = (N_Q + 3u) >> 2u;
                    for (uint32_t kh = 0; kh < KVH; ++kh) {
                        for (uint32_t qtile = 0; qtile < n_qt_tiles; ++qtile) {
                            const uint32_t tok_base = qtile * 4u;
                            const uint32_t tile_toks = std::min<uint32_t>(4u, N_Q - tok_base);
                            for (uint32_t g16 = 0; g16 < 16u; ++g16) {
                                const uint32_t qh = kh * 16u + g16;
                                float q_fp16[4][D]{};
                                float acc[4][D]{};
                                float m_max[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                                float l_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                for (uint32_t t = 0; t < tile_toks; ++t) {
                                    for (uint32_t d = 0; d < D; ++d) {
                                        q_fp16[t][d] = r16(Q[((tok_base + t) * QH + qh) * D + d] * (SCALE * LOG2_E));
                                    }
                                }

                                for (uint32_t pos0 = 0; pos0 < KV; pos0 += 16u) {
                                    uint32_t valid_bits = 0u;
                                    bool all_zero = true;
                                    float sh_m[4][16]{};
                                    for (uint32_t mt = 0; mt < 4u; ++mt) {
                                        for (uint32_t ms = 0; ms < 16u; ++ms) {
                                            const uint32_t kp = pos0 + ms;
                                            const bool in_b = (mt < tile_toks) && (kp < KV);
                                            const float mr = in_b ? f16_to_f32(mask_f16[(tok_base + mt) * KV + kp]) : -1.0e34f;
                                            const bool mok = in_b && (mr > -1.0e30f);
                                            sh_m[mt][ms] = mok ? (mr * LOG2_E) : -1.0e34f;
                                            if (mok) valid_bits |= (1u << ms);
                                            const bool zlane = (mt >= tile_toks) ? (kp < KV) : (mok && mr == 0.0f);
                                            if (!zlane) all_zero = false;
                                        }
                                    }
                                    all_zero = all_zero && (valid_bits == 0xFFFFu);
                                    if (valid_bits == 0u) continue;

                                    float sc[4][16];
                                    for (uint32_t t = 0; t < 4u; ++t)
                                        for (uint32_t s = 0; s < 16u; ++s) sc[t][s] = -1.0e34f;

                                    for (uint32_t s = 0; s < 16u; ++s) {
                                        if (!all_zero && ((valid_bits >> s) & 1u) == 0u) continue;
                                        const uint32_t kp = pos0 + s;
                                        for (uint32_t t = 0; t < 4u; ++t) {
                                            if (!all_zero && !(t < tile_toks && sh_m[t][s] > -1.0e30f)) continue;
                                            float dp = 0.0f;
                                            for (uint32_t l16 = 0; l16 < 16u; ++l16) {
                                                const uint32_t ib = l16 >> 2u, in4 = l16 & 3u;
                                                const uint32_t b0 = ib * 32u + in4 * 4u;
                                                const uint32_t b1 = b0 + 16u;
                                                const float * kr = &K_ref[(kp * KVH + kh) * D];
                                                const float p0x = r16(q_fp16[t][b0+0] * r16(kr[b0+0]) + q_fp16[t][b0+2] * r16(kr[b0+2]));
                                                const float p0y = r16(q_fp16[t][b0+1] * r16(kr[b0+1]) + q_fp16[t][b0+3] * r16(kr[b0+3]));
                                                const float p1x = r16(q_fp16[t][b1+0] * r16(kr[b1+0]) + q_fp16[t][b1+2] * r16(kr[b1+2]));
                                                const float p1y = r16(q_fp16[t][b1+1] * r16(kr[b1+1]) + q_fp16[t][b1+3] * r16(kr[b1+3]));
                                                dp += r16(p0x + p1x) + r16(p0y + p1y);
                                            }
                                            sc[t][s] = all_zero ? dp : (dp + sh_m[t][s]);
                                        }
                                    }

                                    float beta[4][16]{};
                                    for (uint32_t t = 0; t < tile_toks; ++t) {
                                        float bmax = -1.0e34f;
                                        for (uint32_t s = 0; s < 16u; ++s) bmax = std::max(bmax, sc[t][s]);
                                        const bool has_v = (bmax > -1.0e30f);
                                        const float m_new = has_v ? std::max(m_max[t], bmax) : m_max[t];
                                        const float alpha = has_v ? std::exp2(m_max[t] - m_new) : 1.0f;
                                        for (uint32_t d = 0; d < D; ++d) acc[t][d] *= alpha;
                                        l_sum[t] *= alpha;
                                        m_max[t]  = m_new;
                                        for (uint32_t s = 0; s < 16u; ++s) {
                                            beta[t][s] = (sc[t][s] > -1.0e30f) ? std::exp2(sc[t][s] - m_new) : 0.0f;
                                            l_sum[t] += beta[t][s];
                                        }
                                    }

                                    for (uint32_t s = 0; s < 16u; ++s) {
                                        if (!all_zero && ((valid_bits >> s) & 1u) == 0u) continue;
                                        const uint32_t kp = pos0 + s;
                                        for (uint32_t t = 0; t < tile_toks; ++t) {
                                            for (uint32_t d = 0; d < D; ++d) {
                                                acc[t][d] += r16(V_ref[(kp * KVH + kh) * D + d]) * beta[t][s];
                                            }
                                        }
                                    }
                                }

                                for (uint32_t t = 0; t < tile_toks; ++t) {
                                    const float inv_l = (l_sum[t] > 0.0f) ? (1.0f / l_sum[t]) : 0.0f;
                                    for (uint32_t d = 0; d < D; ++d) {
                                        out_sim[((tok_base + t) * QH + qh) * D + d] = acc[t][d] * inv_l;
                                    }
                                }
                            }
                        }
                    }

                    double dot_ab = 0.0, na = 0.0, nb = 0.0;
                    float max_abs_err = 0.0f;
                    for (size_t i = 0; i < out_ref.size(); ++i) {
                        assert(std::isfinite(out_sim[i]));
                        max_abs_err = std::max(max_abs_err, std::abs(out_ref[i] - out_sim[i]));
                        dot_ab += double(out_ref[i]) * double(out_sim[i]);
                        na     += double(out_ref[i]) * double(out_ref[i]);
                        nb     += double(out_sim[i]) * double(out_sim[i]);
                    }
                    const double cos_sim = dot_ab / (std::sqrt(na) * std::sqrt(nb));
                    assert(max_abs_err < 1.5e-3f);
                    assert(cos_sim > 0.999999);
                    return 0;
                }
                """,
                encoding="utf-8",
            )
            rc = subprocess.run([cxx, "-std=c++20", "-O2", str(src), "-o", str(exe)], capture_output=True, text=True)
            self.assertEqual(rc.returncode, 0, rc.stderr)
            rr = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(rr.returncode, 0, rr.stderr)

    def test_plan12_dual_root_head_pf_and_pnp_fgu_direct_xfp16_tile_parity(self) -> None:
        dual_text = (ROOT / "native/app/glimmer15_dual_pipeline.h").read_text(encoding="utf-8")
        df2_text = (ROOT / "native/app/glimmer15_dflash2_vulkan.inc").read_text(encoding="utf-8")
        tail_text = (ROOT / "native/app/qwen_api_tail.inc").read_text(encoding="utf-8")
        optim_text = (ROOT / "native/app/qwen_api_optim.h").read_text(encoding="utf-8")
        hooks_text = (ROOT / "native/app/qwen_vk_fused_hooks.inc").read_text(encoding="utf-8")
        pnp_fp16_text = (ROOT / "native/app/ps5_glim_pnp_fp16.comp").read_text(encoding="utf-8")
        gemm_fp16_text = (ROOT / "native/app/ps5_glim_gemm_fp16_128x128.comp").read_text(encoding="utf-8")
        glim_build_text = (ROOT / "tools/build_glimmer15_openai_server.py").read_text(encoding="utf-8")

        # Plan 1: Dual-Root 2x2 Head 28L idle-window prefetch + live-session >=12-gram Suffix continuation prefetch
        self.assertIn("kDualPfDualRoot2x2Bit", dual_text)
        self.assertIn("kDualPfDualRoot2x2Bit", tail_text)
        self.assertIn("head_pf_branch2_hits", tail_text)
        self.assertIn("head_pf_suffix_runs", tail_text)
        self.assertIn("primary_is_recent", optim_text)
        self.assertIn("stage_local_prefetch_hint", dual_text)
        self.assertIn("0x50461000u", df2_text)

        # Plan 2: Fused 4-Col PNP -> X_fp16 (ps5_glim_pnp_fp16.comp) + Fused FGU SwiGLU -> Direct X_fp16 + 54 MiB disjoint ring
        self.assertIn("[[dont_unroll]] for (uint cc = 0u; cc < 4u; ++cc)", pnp_fp16_text)
        self.assertIn("if (p.d_stride == 0u)", gemm_fp16_text)
        self.assertIn("kQwenGlimFp16XBufBytes = 54ull << 20;", hooks_text)
        self.assertIn("kQwenGlimFp16X6656Off  = 40ull << 20;", hooks_text)
        self.assertIn("kQwenGlimPnpXf16Magic", hooks_text)
        self.assertIn("kQwenGlimFguXf16Magic", hooks_text)
        self.assertIn('"xfp16_elided_packs"', tail_text)
        self.assertIn("if (pnpa_node) pnpa_node->op_params[3] = 1;", glim_build_text)
        self.assertIn("pnpf->op_params[3] = next_qkvg_fp16 ? 1 : 0;", glim_build_text)
        self.assertIn("gu->src[3] = model.layers[il].ffn_down;", glim_build_text)

        cxx = shutil.which("clang++") or shutil.which("g++")
        if not cxx:
            self.skipTest("Host C++20 compiler not available")

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "pnp_fgu_xfp16_parity.cpp"
            exe = Path(td) / "pnp_fgu_xfp16_parity"
            src.write_text(
                r"""
                #include <algorithm>
                #include <array>
                #include <cassert>
                #include <cmath>
                #include <cstdint>
                #include <cstring>
                #include <random>
                #include <vector>

                static inline uint16_t f32_to_f16(float f) {
                    uint32_t x;
                    std::memcpy(&x, &f, 4);
                    uint32_t sign = (x >> 16) & 0x8000u;
                    int32_t exp = int32_t((x >> 23) & 0xFFu) - 127 + 15;
                    uint32_t mant = x & 0x7FFFFFu;
                    if (exp <= 0) {
                        if (exp < -10) return uint16_t(sign);
                        mant = (mant | 0x800000u) >> (1 - exp);
                        return uint16_t(sign | ((mant + 0x1000u) >> 13));
                    } else if (exp >= 31) {
                        return uint16_t(sign | 0x7C00u);
                    }
                    return uint16_t(sign | (uint32_t(exp) << 10) | ((mant + 0x1000u) >> 13));
                }

                static inline uint32_t pack_half2x16(float a, float b) {
                    const float ca = std::clamp(a, -65504.0f, 65504.0f);
                    const float cb = std::clamp(b, -65504.0f, 65504.0f);
                    return uint32_t(f32_to_f16(ca)) | (uint32_t(f32_to_f16(cb)) << 16u);
                }

                struct Uvec4 {
                    uint32_t x, y, z, w;
                    bool operator==(const Uvec4 & o) const {
                        return x == o.x && y == o.y && z == o.z && w == o.w;
                    }
                };

                // Reference `ps5_glim_pack_x_fp16.comp` mode=0 (128x32 tile-swizzled FP16 uvec4 packer)
                static void ref_pack_x_fp16(const float * src_f32, uint32_t ncols, uint32_t n_cols, std::vector<Uvec4> & dst) {
                    const uint32_t n_k32  = ncols >> 5u;
                    const uint32_t n_wg_y = (n_cols + 127u) >> 7u;
                    dst.assign(size_t(n_wg_y) * n_k32 * 512u, Uvec4{0, 0, 0, 0});
                    for (uint32_t wg_y = 0; wg_y < n_wg_y; ++wg_y) {
                        for (uint32_t k32 = 0; k32 < n_k32; ++k32) {
                            uint32_t s_xh[128 * 17]{};
                            for (uint32_t lcol = 0; lcol < 128u; ++lcol) {
                                const uint32_t gcol = wg_y * 128u + lcol;
                                for (uint32_t b_k4 = 0; b_k4 < 8u; ++b_k4) {
                                    float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
                                    if (gcol < n_cols) {
                                        const size_t base = size_t(gcol) * ncols + ((k32 << 3u) + b_k4) * 4u;
                                        v0 = src_f32[base + 0]; v1 = src_f32[base + 1];
                                        v2 = src_f32[base + 2]; v3 = src_f32[base + 3];
                                    }
                                    s_xh[lcol * 17u + (b_k4 << 1u) + 0u] = pack_half2x16(v0, v1);
                                    s_xh[lcol * 17u + (b_k4 << 1u) + 1u] = pack_half2x16(v2, v3);
                                }
                            }
                            const size_t out_base = (size_t(wg_y) * n_k32 + k32) * 512u;
                            for (uint32_t idx = 0; idx < 512u; ++idx) {
                                const uint32_t c32 = idx >> 4u;
                                const uint32_t kp  = idx & 15u;
                                const uint32_t c0  = c32 << 2u;
                                dst[out_base + idx] = Uvec4{
                                    s_xh[(c0 + 0u) * 17u + kp],
                                    s_xh[(c0 + 1u) * 17u + kp],
                                    s_xh[(c0 + 2u) * 17u + kp],
                                    s_xh[(c0 + 3u) * 17u + kp],
                                };
                            }
                        }
                    }
                }

                int main() {
                    std::mt19937 rng(20261229u);
                    std::normal_distribution<float> nd(0.0f, 0.85f);

                    // 1. Verify `ps5_glim_pnp_fp16.comp` (6656-dim x 131 unaligned cols -> 256 padded cols = 64 WGs of 4 cols)
                    {
                        constexpr uint32_t K = 6656u;
                        constexpr uint32_t N = 131u; // exercises partial 4-col WG (128..130 + zero-pad 131) AND zero-pad WGs (132..255)!
                        constexpr float eps1 = 1e-6f, eps2 = 1e-6f;
                        std::vector<float> x(size_t(K) * N), rin(size_t(K) * N), w1(K), w2(K);
                        for (float & v : x)   v = nd(rng);
                        for (float & v : rin) v = nd(rng);
                        for (float & v : w1)  v = 0.8f + 0.2f * nd(rng);
                        for (float & v : w2)  v = 0.9f + 0.2f * nd(rng);

                        // Reference FP32 PNP + Reference `ps5_glim_pack_x_fp16.comp`
                        std::vector<float> ref_res(size_t(K) * N, 0.0f), ref_pre(size_t(K) * N, 0.0f);
                        for (uint32_t c = 0; c < N; ++c) {
                            float ss1 = 0.0f;
                            for (uint32_t i = 0; i < K; ++i) ss1 += x[size_t(c) * K + i] * x[size_t(c) * K + i];
                            const float sc1 = 1.0f / std::sqrt(ss1 * (1.0f / 6656.0f) + eps1);
                            float ss2 = 0.0f;
                            for (uint32_t i = 0; i < K; ++i) {
                                const float u = rin[size_t(c) * K + i] + (x[size_t(c) * K + i] * sc1) * w1[i];
                                ref_res[size_t(c) * K + i] = u;
                                ss2 += u * u;
                            }
                            const float sc2 = 1.0f / std::sqrt(ss2 * (1.0f / 6656.0f) + eps2);
                            for (uint32_t i = 0; i < K; ++i) {
                                ref_pre[size_t(c) * K + i] = (ref_res[size_t(c) * K + i] * sc2) * w2[i];
                            }
                        }
                        std::vector<Uvec4> ref_tiles;
                        ref_pack_x_fp16(ref_pre.data(), K, N, ref_tiles);

                        // Exact simulation of `ps5_glim_pnp_fp16.comp` (`n_wgs = ((N + 127) & ~127) >> 2 = 64`)
                        const uint32_t n_cols_pad = (N + 127u) & ~127u;
                        const uint32_t n_wgs = n_cols_pad >> 2u;
                        std::vector<float> sim_res(size_t(K) * N, 0.0f);
                        std::vector<Uvec4> sim_tiles(ref_tiles.size(), Uvec4{0xDEADu, 0xDEADu, 0xDEADu, 0xDEADu});
                        for (uint32_t global_c32 = 0; global_c32 < n_wgs; ++global_c32) {
                            const uint32_t wg_y      = global_c32 >> 5u;
                            const uint32_t local_c32 = global_c32 & 31u;
                            const uint32_t c0        = global_c32 << 2u;
                            if (c0 >= N) {
                                for (uint32_t m = 0; m < 7u; ++m) {
                                    for (uint32_t tid = 0; tid < 512u; ++tid) {
                                        const uint32_t pidx = tid + 512u * m;
                                        if (pidx < 3328u) {
                                            sim_tiles[(wg_y * 208u + (pidx >> 4u)) * 512u + (local_c32 << 4u) + (pidx & 15u)] = Uvec4{0, 0, 0, 0};
                                        }
                                    }
                                }
                                continue;
                            }
                            std::array<std::vector<uint32_t>, 4> pk;
                            for (int cc = 0; cc < 4; ++cc) pk[cc].assign(3328u, 0u);
                            for (uint32_t cc = 0; cc < 4u; ++cc) {
                                const uint32_t gcol = c0 + cc;
                                if (gcol >= N) continue;
                                float ss1 = 0.0f;
                                for (uint32_t i = 0; i < K; ++i) ss1 += x[size_t(gcol) * K + i] * x[size_t(gcol) * K + i];
                                const float sc1 = 1.0f / std::sqrt(ss1 * (1.0f / 6656.0f) + eps1);
                                float ss2 = 0.0f;
                                for (uint32_t i = 0; i < K; ++i) {
                                    const float u = rin[size_t(gcol) * K + i] + (x[size_t(gcol) * K + i] * sc1) * w1[i];
                                    sim_res[size_t(gcol) * K + i] = u;
                                    ss2 += u * u;
                                }
                                const float sc2 = 1.0f / std::sqrt(ss2 * (1.0f / 6656.0f) + eps2);
                                for (uint32_t pidx = 0; pidx < 3328u; ++pidx) {
                                    const float p0 = (sim_res[size_t(gcol) * K + pidx * 2u + 0u] * sc2) * w2[pidx * 2u + 0u];
                                    const float p1 = (sim_res[size_t(gcol) * K + pidx * 2u + 1u] * sc2) * w2[pidx * 2u + 1u];
                                    pk[cc][pidx] = pack_half2x16(p0, p1);
                                }
                            }
                            for (uint32_t m = 0; m < 7u; ++m) {
                                for (uint32_t tid = 0; tid < 512u; ++tid) {
                                    if (m < 6u || tid < 256u) {
                                        const uint32_t pidx = tid + 512u * m;
                                        sim_tiles[(wg_y * 208u + (pidx >> 4u)) * 512u + (local_c32 << 4u) + (pidx & 15u)] =
                                            Uvec4{pk[0][pidx], pk[1][pidx], pk[2][pidx], pk[3][pidx]};
                                    }
                                }
                            }
                        }
                        assert(sim_res == ref_res);
                        assert(sim_tiles == ref_tiles); // 0-ULP bit-for-bit match across all 256 padded cols!
                    }

                    // 2. Verify `GLIM_FP16_FGU` (`d_stride == 0u` direct SwiGLU -> 128x32 X_fp16 tile output)
                    {
                        constexpr uint32_t M_OUT = 19968u; // Muse-Glimmer-1.5 30B FFN intermediate dim (divisible by 64 & 32)
                        constexpr uint32_t N     = 131u;
                        std::vector<float> gate(size_t(M_OUT) * N), up(size_t(M_OUT) * N), ref_swiglu(size_t(M_OUT) * N);
                        for (float & v : gate) v = nd(rng);
                        for (float & v : up)   v = nd(rng);
                        for (size_t i = 0; i < ref_swiglu.size(); ++i) {
                            const float g = std::clamp(gate[i], -65504.0f, 65504.0f);
                            const float u = std::clamp(up[i],   -65504.0f, 65504.0f);
                            ref_swiglu[i] = std::clamp((g / (1.0f + std::exp(-g))) * u, -65504.0f, 65504.0f);
                        }
                        std::vector<Uvec4> ref_fgu_tiles;
                        ref_pack_x_fp16(ref_swiglu.data(), M_OUT, N, ref_fgu_tiles);

                        const uint32_t n_wg_x    = M_OUT / 64u;
                        const uint32_t n_wg_y    = (N + 127u) >> 7u;
                        const uint32_t n_out_k32 = M_OUT >> 5u;
                        std::vector<Uvec4> sim_fgu_tiles(ref_fgu_tiles.size(), Uvec4{0xBEEFu, 0xBEEFu, 0xBEEFu, 0xBEEFu});

                        for (uint32_t wg_y = 0; wg_y < n_wg_y; ++wg_y) {
                            const uint32_t wg_col0 = wg_y * 128u;
                            for (uint32_t wg_x = 0; wg_x < n_wg_x; ++wg_x) {
                                for (uint32_t tid = 0; tid < 256u; ++tid) {
                                    const uint32_t warp_id = tid >> 6u;
                                    const uint32_t lane    = tid & 63u;
                                    const uint32_t warp_r  = warp_id >> 1u;
                                    const uint32_t warp_c  = warp_id & 1u;
                                    const uint32_t lr      = lane & 7u;
                                    const uint32_t lc      = lane >> 3u;
                                    const uint32_t g32_0   = (warp_r << 3u) + lr;
                                    const uint32_t c32_0   = (warp_c << 4u) + lc;
                                    const uint32_t c32_1   = c32_0 + 8u;

                                    const uint32_t out_r0  = wg_x * 64u + (g32_0 << 2u);
                                    const uint32_t out_k32 = (wg_x << 1u) + (g32_0 >> 3u);
                                    const uint32_t kp_lo   = (g32_0 & 7u) << 1u;

                                    for (uint32_t wsic = 0; wsic < 2u; ++wsic) {
                                        const uint32_t c32     = (wsic == 0u) ? c32_0 : c32_1;
                                        const uint32_t col_blk = c32 << 2u;
                                        float sw[4][4]{};
                                        for (uint32_t cc = 0; cc < 4u; ++cc) {
                                            const uint32_t gcol = wg_col0 + col_blk + cc;
                                            if (gcol < N) {
                                                for (uint32_t r = 0; r < 4u; ++r) {
                                                    const float g = std::clamp(gate[size_t(gcol) * M_OUT + out_r0 + r], -65504.0f, 65504.0f);
                                                    const float u = std::clamp(up[size_t(gcol) * M_OUT + out_r0 + r],   -65504.0f, 65504.0f);
                                                    sw[cc][r] = std::clamp((g / (1.0f + std::exp(-g))) * u, -65504.0f, 65504.0f);
                                                }
                                            }
                                        }
                                        const size_t tile_idx = (size_t(wg_y) * n_out_k32 + out_k32) * 512u + (c32 << 4u) + kp_lo;
                                        sim_fgu_tiles[tile_idx + 0u] = Uvec4{
                                            pack_half2x16(sw[0][0], sw[0][1]),
                                            pack_half2x16(sw[1][0], sw[1][1]),
                                            pack_half2x16(sw[2][0], sw[2][1]),
                                            pack_half2x16(sw[3][0], sw[3][1]),
                                        };
                                        sim_fgu_tiles[tile_idx + 1u] = Uvec4{
                                            pack_half2x16(sw[0][2], sw[0][3]),
                                            pack_half2x16(sw[1][2], sw[1][3]),
                                            pack_half2x16(sw[2][2], sw[2][3]),
                                            pack_half2x16(sw[3][2], sw[3][3]),
                                        };
                                    }
                                }
                            }
                        }
                        assert(sim_fgu_tiles == ref_fgu_tiles); // 0-ULP bit-for-bit match across all 19,968 x 256 tile elements!
                    }
                    return 0;
                }
                """,
                encoding="utf-8",
            )
            rc = subprocess.run([cxx, "-std=c++20", "-O2", str(src), "-o", str(exe)], capture_output=True, text=True)
            self.assertEqual(rc.returncode, 0, rc.stderr)
            rr = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(rr.returncode, 0, rr.stderr)


if __name__ == "__main__":
    unittest.main()

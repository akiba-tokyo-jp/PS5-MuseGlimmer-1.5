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
            self.assertEqual(len(spv_files), 14)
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

        fgu_comp = (ROOT / "native/app/ps5_glim_ffn_gu.comp").read_text(encoding="utf-8")
        s256 = fgu_comp.index("const uint ps5_iq2_packed32[256] = uint[256](")
        e256 = fgu_comp.index(");", s256) + 2
        arr256 = (
            fgu_comp[s256:e256]
            .replace("ps5_iq2_packed32[256] = uint[256](", "ps5_iq2xs_lut[256] = {")
            .replace(");", "};")
            .replace("const uint ", "static const uint32_t ")
        )

        s512 = fgu_comp.index("const uint ps5_iq2_packed32[512] = uint[512](")
        e512 = fgu_comp.index(");", s512) + 2
        arr512 = (
            fgu_comp[s512:e512]
            .replace("ps5_iq2_packed32[512] = uint[512](", "ps5_iq2s_lut[512] = {")
            .replace(");", "};")
            .replace("const uint ", "static const uint32_t ")
        )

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

                {arr256}
                {arr512}

                static inline uint64_t decode_code16(uint32_t code16) {{
                    uint64_t out = 0;
                    for (uint32_t b = 0; b < 8u; ++b) {{
                        const uint32_t t = (code16 >> (2u * b)) & 3u;
                        const uint64_t byte_val = uint64_t(8u + 17u * t + (t >> 1u));
                        out |= (byte_val << (8u * b));
                    }}
                    return out;
                }}

                int main() {{
                    for (uint32_t idx = 0; idx < 512u; ++idx) {{
                        const uint32_t w = ps5_iq2xs_lut[idx >> 1u];
                        const uint32_t c = (idx & 1u) ? (w >> 16u) : (w & 0xFFFFu);
                        assert(decode_code16(c) == iq2xs_grid[idx]);
                    }}
                    for (uint32_t idx = 0; idx < 1024u; ++idx) {{
                        const uint32_t w = ps5_iq2s_lut[idx >> 1u];
                        const uint32_t c = (idx & 1u) ? (w >> 16u) : (w & 0xFFFFu);
                        assert(decode_code16(c) == iq2s_grid[idx]);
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
        self.assertIn('"qwen_glim_fgu_%d"', patched)
        self.assertIn('"qwen_argmax_m"', patched)
        self.assertNotIn("ggml_tanh(ctx0, cur)", patched)
        # Ensure consecutive Qcur norm+RoPE precedes Kcur norm+RoPE for ggml-vulkan RMS_NORM_MUL_ROPE fusion
        self.assertLess(
            patched.index('cb(Qcur, "Qcur_rope", il);'),
            patched.index('cb(Kcur, "Kcur_normed", il);'),
        )

    def test_session_suffix_drafter_and_flash_attn_direct_ram_chunking_contracts(self) -> None:
        optim_text = (ROOT / "native/app/qwen_api_optim.h").read_text(encoding="utf-8")
        hooks_text = (ROOT / "native/app/qwen_vk_fused_hooks.inc").read_text(encoding="utf-8")
        self.assertIn("class GlimmerSessionSuffixDrafter", optim_text)
        self.assertIn("verify_toks[5]", optim_text)
        # Ensure flash_attn 32-token sub-chunker is active across all titles to preserve >=1,024 MiB Direct RAM headroom
        fa_idx = hooks_text.rindex("void __wrap__Z18ggml_vk_flash_attn")
        fa_body = hooks_text[fa_idx : fa_idx + 1400]
        self.assertNotIn("#if !defined(GLIMMER15_NATIVE_TITLE)", fa_body)
        self.assertIn("q->ne[1] > 32", fa_body)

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

        # 1. Direct-VGPR unrolled c5 loops in all 3 Wave64 shaders + dual-LDS VOP3 c1 / compact XOR c5 in ffn_gu
        for sh_name, sh_txt in (("ffn_gu", fgu_text), ("mmv", mmv_text), ("qkvg", qkvg_text)):
            self.assertIn("[[unroll]] for (uint c = 0u; c < uint(MAX_COLS); ++c)", sh_txt, sh_name)
            self.assertIn("min(c, active_cols - 1u)", sh_txt, sh_name)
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


if __name__ == "__main__":
    unittest.main()

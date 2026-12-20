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


if __name__ == "__main__":
    unittest.main()

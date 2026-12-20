# SPDX-License-Identifier: MIT
"""Phase 2 shader tests: Wave64 SPIR-V compilation, < 32 KiB SQC I-cache budget, and C++20 numerical parity."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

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


class Glimmer15Phase2ShadersTest(unittest.TestCase):
    def test_glimmer15_wave64_iq_and_rmsnorm6656_shaders_compile_and_fit_sqc_icache(self) -> None:
        ws, ls = _load_paths()
        if ws is None or ls is None:
            self.skipTest("PS5 shader toolchain / llama_src paths not configured")

        glslc = ws / "toolchain/shaderc-clang64/clang64/bin/glslc.exe"
        spirv_val = ws / "toolchain/msys-clang64/clang64/bin/spirv-val.exe"
        vk_shaders = ls / "ggml/src/ggml-vulkan/vulkan-shaders"
        app_inc = ROOT / "native/app"

        target_names = {
            "rms_norm_f32",
            "rms_norm_mul_add_f32",
            "mul_mat_vec_iq4_xs_f32_f32_subgroup_no_shmem",
            "mul_mat_vec_iq4_xs_f32_f32_subgroup",
            "mul_mat_vec_iq3_xxs_f32_f32_subgroup_no_shmem",
            "mul_mat_vec_iq3_xxs_f32_f32_subgroup",
            "mul_mat_vec_iq2_s_f32_f32_subgroup_no_shmem",
            "mul_mat_vec_iq2_s_f32_f32_subgroup",
            "mul_mat_vec_iq2_xs_f32_f32_subgroup_no_shmem",
            "mul_mat_vec_iq2_xs_f32_f32_subgroup",
        }
        specs = [s for s in base.make_ps5_compute_shader_specs() if s[0] in target_names]
        self.assertEqual(len(specs), 10)

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            for name, src_file, defines, use_opt in specs:
                spv = tdir / f"{name}.spv"
                cmd = [
                    str(glslc),
                    "-fshader-stage=compute",
                    "--target-env=vulkan1.2",
                    *(("-O",) if use_opt else ()),
                    f"-I{vk_shaders.as_posix()}",
                    *[f"-D{k}={v}" for k, v in defines.items()],
                    str(app_inc / src_file),
                    "-o",
                    str(spv),
                ]
                rc = subprocess.run(cmd, capture_output=True, text=True)
                self.assertEqual(rc.returncode, 0, f"{name} glslc failed:\n{rc.stderr}")
                rv = subprocess.run(
                    [str(spirv_val), "--target-env", "vulkan1.2", str(spv)],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(rv.returncode, 0, f"{name} spirv-val failed:\n{rv.stderr}")
                spv_bytes = spv.stat().st_size
                self.assertGreater(spv_bytes, 0)
                self.assertEqual(spv_bytes % 4, 0)
                self.assertLessEqual(
                    spv_bytes,
                    32768,
                    f"{name} ({spv_bytes} B) exceeds 32 KiB RDNA 2 SQC I-cache budget",
                )

    def test_bit_exact_iq4nl_bitfield_iq2s_ternary_lut_and_rmsnorm6656_parity(self) -> None:
        cxx = shutil.which("clang++") or shutil.which("g++")
        _, ls = _load_paths()
        if not cxx or ls is None:
            self.skipTest("Host C++20 compiler or llama_src not available")

        # Extract the exact 512-word ps5_iq2s_packed32 array literal from ps5_iq2_s_vec.comp
        iq2s_comp = (ROOT / "native/app/ps5_iq2_s_vec.comp").read_text(encoding="utf-8")
        arr_start = iq2s_comp.index("const uint ps5_iq2s_packed32[512] = uint[512](")
        arr_end = iq2s_comp.index(");", arr_start) + 2
        glsl_arr_body = iq2s_comp[arr_start:arr_end].replace("uint[512](", "{").replace(");", "};").replace("const uint ", "static const uint32_t ")

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "shader_parity.cpp"
            exe = Path(td) / "shader_parity"
            src.write_text(
                f'''
                #define GGML_COMMON_IMPL_C
                #define GGML_COMMON_DECL_C
                #include "ggml-common.h"
                #include <cmath>
                #include <cstdint>
                #include <cassert>
                #include <vector>

                {glsl_arr_body}

                static inline int iq4nl_val_sgpr(uint32_t idx) {{
                    const uint32_t lut[4] = {{0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u}};
                    const uint32_t w = lut[idx >> 2u];
                    const uint32_t shift = (idx & 3u) << 3u;
                    return int(int8_t((w >> shift) & 0xFFu));
                }}

                static inline uint64_t decode_iq2s_entry(uint32_t idx) {{
                    const uint32_t word = ps5_iq2s_packed32[idx >> 1u];
                    const uint32_t code16 = (idx & 1u) != 0u ? (word >> 16u) : (word & 0xFFFFu);
                    uint64_t out = 0;
                    for (uint32_t b = 0; b < 8u; ++b) {{
                        const uint32_t t = (code16 >> (2u * b)) & 3u;
                        const uint64_t byte_val = uint64_t(8u + 17u * t + (t >> 1u));
                        out |= (byte_val << (8u * b));
                    }}
                    return out;
                }}

                int main() {{
                    // 1. Exact 16-entry IQ4_NL SGPR bitfield LUT check
                    for (uint32_t n = 0; n < 16u; ++n) {{
                        assert(iq4nl_val_sgpr(n) == int(kvalues_iq4nl[n]));
                    }}

                    // 2. Exact 1,024-entry IQ2_S 2-bit ternary LUT vs upstream iq2s_grid[1024]
                    for (uint32_t idx = 0; idx < 1024u; ++idx) {{
                        assert(decode_iq2s_entry(idx) == iq2s_grid[idx]);
                    }}

                    // 3. Exact 13x512 VGPR-cached rms_norm_eq6656 vs F64 reference
                    constexpr uint32_t N = 6656u;
                    constexpr float eps = 1e-5f;
                    std::vector<float> x(N), w(N), r(N), out_gpu(N, 0.0f);
                    for (uint32_t i = 0; i < N; ++i) {{
                        x[i] = std::sin(float(i) * 0.031f) * 1.7f;
                        w[i] = 1.0f + std::cos(float(i) * 0.019f) * 0.15f;
                        r[i] = -0.35f * std::sin(float(i) * 0.011f);
                    }}

                    // Simulate 512 lanes holding v[13] in VGPRs
                    float sum_lanes[512]{{}};
                    float vgpr[512][13]{{}};
                    for (uint32_t tid = 0; tid < 512u; ++tid) {{
                        float acc = 0.0f;
                        for (uint32_t k = 0; k < 13u; ++k) {{
                            const float val = x[tid + (k << 9u)];
                            vgpr[tid][k] = val;
                            acc = std::fma(val, val, acc);
                        }}
                        sum_lanes[tid] = acc;
                    }}
                    float total_sq = 0.0f;
                    for (uint32_t tid = 0; tid < 512u; ++tid) total_sq += sum_lanes[tid];
                    const float scale = 1.0f / std::sqrt(total_sq / float(N) + eps);
                    for (uint32_t tid = 0; tid < 512u; ++tid) {{
                        for (uint32_t k = 0; k < 13u; ++k) {{
                            const uint32_t col = tid + (k << 9u);
                            out_gpu[col] = vgpr[tid][k] * scale * w[col] + r[col];
                        }}
                    }}

                    double ref_sq = 0.0;
                    for (uint32_t i = 0; i < N; ++i) ref_sq += double(x[i]) * double(x[i]);
                    const double ref_scale = 1.0 / std::sqrt(ref_sq / double(N) + double(eps));
                    double max_err = 0.0;
                    for (uint32_t i = 0; i < N; ++i) {{
                        const double ref_y = double(x[i]) * ref_scale * double(w[i]) + double(r[i]);
                        const double err = std::abs(double(out_gpu[i]) - ref_y);
                        if (err > max_err) max_err = err;
                    }}
                    assert(max_err < 1e-5);
                    return 0;
                }}
                ''',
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


if __name__ == "__main__":
    unittest.main()

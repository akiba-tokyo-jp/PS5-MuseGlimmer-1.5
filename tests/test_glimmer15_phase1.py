# SPDX-License-Identifier: MIT
"""Phase 1 host tests: glimmer15.py safety, C++20 resident layout, llama.cpp patch 0006, and Profile B quantizer/packer."""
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

import convert_glimmer15 as conv
import glimmer15 as g15


def _find_llama_src() -> Path | None:
    env_p = os.environ.get("LLAMA_SRC")
    if env_p and Path(env_p).is_dir():
        return Path(env_p).resolve()
    cfg = ROOT / ".local/host-paths.private.json"
    if cfg.is_file():
        data = json.loads(cfg.read_text(encoding="utf-8"))
        cand = Path(data.get("llama_src", ""))
        if cand.is_dir():
            return cand.resolve()
    return None


def _find_clangxx() -> Path | None:
    for name in ("clang++", "g++"):
        w = shutil.which(name)
        if w:
            return Path(w)
    return None


class Glimmer15Phase1Test(unittest.TestCase):
    def test_safe_name_and_relpath_reject_traversal(self) -> None:
        self.assertEqual(g15.safe_name("model-00001-of-00012.safetensors"), "model-00001-of-00012.safetensors")
        self.assertEqual(g15.safe_relpath("chat_template.jinja"), "chat_template.jinja")
        for bad in ("", ".", "..", "../secret", "/etc/passwd", "a\\b", "C:foo", "sub/../../x"):
            with self.assertRaises(ValueError):
                g15.safe_name(bad)
        for bad_rel in ("", "/abs/path", "../up", "a/b/c/d/too_deep", "bad$char.json"):
            with self.assertRaises(ValueError):
                g15.safe_relpath(bad_rel)

    def test_verify_glimmer15_config_and_atem_template_contract(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            cfg = {
                "architectures": ["MuseGlimmerForConditionalGeneration"],
                "model_type": "muse_glimmer",
                "text_config": {
                    "num_hidden_layers": 52,
                    "hidden_size": 6656,
                    "intermediate_size": 19968,
                    "vocab_size": 202048,
                    "num_attention_heads": 32,
                    "num_key_value_heads": 2,
                    "head_dim": 128,
                    "sliding_window": 2048,
                    "qk_scale_factor": 3.87,
                    "final_logit_softcapping": 20.0,
                    "tie_word_embeddings": False,
                },
            }
            (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            (d / "chat_template.jinja").write_text(
                "<|start|>system<|message|><|eom|><|eot|><atem:function_calls></atem:function_calls>",
                encoding="utf-8",
            )
            g15.verify_glimmer15_config_and_tokenizer(d)

            bad_cfg = json.loads(json.dumps(cfg))
            bad_cfg["text_config"]["hidden_size"] = 4096
            (d / "config.json").write_text(json.dumps(bad_cfg), encoding="utf-8")
            with self.assertRaises(ValueError):
                g15.verify_glimmer15_config_and_tokenizer(d)

    def test_cpp20_resident_layout_header_and_model_receipt_validation(self) -> None:
        cxx = _find_clangxx()
        if cxx is None:
            self.skipTest("Host C++20 compiler not available")
        llama_src = _find_llama_src()
        nlohmann_inc = (
            [f"-I{llama_src / 'vendor'}", f"-I{llama_src / 'vendor/nlohmann'}"]
            if llama_src is not None
            else []
        )
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "test_layout.cpp"
            exe = Path(td) / "test_layout"
            src.write_text(
                r'''
                #define GLIMMER15_NATIVE_TITLE 1
                #include "glimmer15/glimmer15_resident_layout.h"
                #include "app/model_receipt.h"
                #include <cassert>
                #include <iostream>
                int main() {
                    using namespace glimmer15;
                    static_assert(kProfileBGpuResidentBytes == 8540197120ull);
                    static_assert(kTokenEmbdQ8RowBytes == 7072ull);
                    static_assert(kTokenEmbdQ8TotalBytes == 1428883456ull);
                    static_assert(kProfileBGpuResidentBytes + kTokenEmbdQ8TotalBytes == 9969080576ull);
                    assert(is_global_attention_layer(3) && !is_global_attention_layer(0));
                    assert(is_edge_ffn_layer(0) && is_edge_ffn_layer(51) && !is_edge_ffn_layer(20));

                    nlohmann::json rec = {
                        {"schema", "ps5-glimmer15-profile-conversion-v1"},
                        {"profile", "profile_b_resident"},
                        {"embd_shard_magic", "MGEMQ801"},
                        {"ssd_prefix_magic", "MGPXSSD1"},
                        {"original_revision", "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"},
                        {"token_embd_format", "Q8_0"},
                        {"trunk_layers", 52},
                        {"gpu_resident_tensors", 730},
                        {"learned_inference_performed", false},
                        {"completed", true},
                        {"mapped_file_bytes", 9969080576ull},
                        {"files", nlohmann::json::array({
                            {{"path", "muse-glimmer-1.5-30b-profile-b.gguf"}, {"bytes", 9969080576ull}, {"sha256", std::string(64, 'a')}}
                        })}
                    };
                    const auto total = qwen_app::validate_model_receipt(rec);
                    assert(total == 9969080576ull);
                    return 0;
                }
                ''',
                encoding="utf-8",
            )
            if not nlohmann_inc:
                self.skipTest("nlohmann/json header directory not configured")
            cmd = [
                str(cxx),
                "-std=c++20",
                "-O2",
                f"-I{ROOT / 'native'}",
                f"-I{ROOT / 'native/app'}",
                *nlohmann_inc,
                str(src),
                "-o",
                str(exe),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)

    def test_patch_0006_applies_cleanly_to_pinned_llama_cpp(self) -> None:
        patch_path = ROOT / "patches/llama/0006-muse-glimmer-15-inkling2-and-prefill-crop.patch"
        self.assertTrue(patch_path.is_file())
        patch_text = patch_path.read_text(encoding="utf-8")
        self.assertIn('tokenizer_pre == "inkling2"', patch_text)
        self.assertIn("ggml_get_rows(ctx0, attn_inp, inp_out_ids)", patch_text)

        llama_src = _find_llama_src()
        if llama_src is None:
            return
        res = subprocess.run(
            ["git", "apply", "--check", str(patch_path)],
            cwd=str(llama_src),
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, f"git apply --check failed:\n{res.stderr}")

    def test_compile_encoders_all_5_ggml_quantizers(self) -> None:
        llama_src = _find_llama_src()
        if llama_src is None:
            self.skipTest("Pinned llama.cpp tree not available for ggml-quants.c")
        with tempfile.TemporaryDirectory() as td:
            enc_dir = Path(td) / "encoders"
            enc_rec = conv.compile_encoders(enc_dir, llama_src)
            self.assertTrue(enc_rec["self_test_passed"])
            self.assertEqual(
                set(enc_rec["self_test_metrics"].keys()),
                {"Q8_0", "IQ4_XS", "IQ3_XXS", "IQ2_S", "IQ2_XS"},
            )
            self.assertEqual(enc_rec["PS5_operations"], 0)

    def test_pack_profile_b_synthetic_gguf(self) -> None:
        llama_src = _find_llama_src()
        if llama_src is None:
            self.skipTest("Pinned llama.cpp tree not available for ggml-quants.c & gguf-py")
        try:
            import numpy as np
        except ModuleNotFoundError:
            self.skipTest("Optional host numpy dependency not installed in current Python environment")
        gguf_py = str(llama_src / "gguf-py")
        if gguf_py not in sys.path:
            sys.path.insert(0, gguf_py)
        import gguf

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            enc_dir = tdir / "encoders"
            enc_rec = conv.compile_encoders(enc_dir, llama_src)
            self.assertTrue(enc_rec["self_test_passed"])

            # Build a miniature synthetic BF16/F32 GGUF + imatrix GGUF exercising all 5 Profile B quantizers
            src_gguf = tdir / "src-mini.gguf"
            w = gguf.GGUFWriter(str(src_gguf), arch="muse-glimmer")
            w.add_uint32("muse-glimmer.block_count", 52)
            w.add_string("tokenizer.ggml.pre", "inkling2")

            rng = np.random.default_rng(42)

            def _bf16_bytes(rows: int, cols: int) -> np.ndarray:
                f32 = rng.standard_normal((rows, cols), dtype=np.float32) * 0.2
                u16 = (f32.view(np.uint32) >> 16).astype(np.uint16)
                return u16

            w.add_tensor("token_embd.weight", _bf16_bytes(4, 256), raw_dtype=gguf.GGMLQuantizationType.BF16)
            w.add_tensor("blk.0.attn_norm.weight", np.ones((256,), dtype=np.float32))
            w.add_tensor("blk.0.attn_q.weight", _bf16_bytes(2, 256), raw_dtype=gguf.GGMLQuantizationType.BF16)
            w.add_tensor("blk.3.attn_q.weight", _bf16_bytes(2, 256), raw_dtype=gguf.GGMLQuantizationType.BF16)
            w.add_tensor("blk.0.ffn_gate.weight", _bf16_bytes(2, 256), raw_dtype=gguf.GGMLQuantizationType.BF16)
            w.add_tensor("blk.10.ffn_gate.weight", _bf16_bytes(2, 256), raw_dtype=gguf.GGMLQuantizationType.BF16)
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()

            imat_gguf = tdir / "imat.gguf"
            iw = gguf.GGUFWriter(str(imat_gguf), arch="imatrix")
            iw.add_tensor("blk.10.ffn_gate.weight.in_sum2", np.linspace(10.0, 50.0, 256, dtype=np.float32))
            iw.add_tensor("blk.10.ffn_gate.weight.counts", np.array([10.0], dtype=np.float32))
            iw.write_header_to_file()
            iw.write_kv_data_to_file()
            iw.write_tensors_to_file()
            iw.close()

            packed_dir = tdir / "packed"
            pack_rec = conv.pack_profile(
                source_gguf_paths=[src_gguf],
                upstream_dir=llama_src,
                encoders_dir=enc_dir,
                out_dir=packed_dir,
                imatrix_path=imat_gguf,
                allow_synthetic_subset=True,
            )
            self.assertEqual(pack_rec["schema"], "ps5-glimmer15-profile-conversion-v1")
            self.assertTrue(pack_rec["imatrix_used"])
            self.assertEqual(pack_rec["tensor_count"], 6)
            types_by_name = {row["name"]: row["type"] for row in pack_rec["tensors"]}
            self.assertEqual(
                types_by_name,
                {
                    "token_embd.weight": "Q8_0",
                    "blk.0.attn_norm.weight": "F32",
                    "blk.0.attn_q.weight": "IQ3_XXS",
                    "blk.3.attn_q.weight": "IQ4_XS",
                    "blk.0.ffn_gate.weight": "IQ2_S",
                    "blk.10.ffn_gate.weight": "IQ2_XS",
                },
            )


if __name__ == "__main__":
    unittest.main()

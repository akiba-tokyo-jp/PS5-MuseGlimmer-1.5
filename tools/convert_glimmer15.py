#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Host conversion, 5-bank Direct-RAM layout audit, and PS5 Profile B GGUF packer
for Muse-Glimmer-1.5-30B (Title PPSA99195, :8088, standalone Profile B).

Supports:
  - compile-encoders : Build and self-test upstream ggml-quants.c host shared library
                       (Q8_0, IQ4_XS, IQ3_XXS, IQ2_S, and imatrix-guided IQ2_XS)
  - audit-plan       : Offline 731-tensor / 5-bank PS5 Direct-RAM & ISWA KV memory pricing
  - convert-bf16     : Convert pinned HF BF16 safetensors to reference BF16 GGUF splits
  - pack-profile     : Quantize and pack standalone Profile B GGUF splits + model-receipt.json

Zero PS5 console network connections, deployments, or learned inference occur here.
"""
from __future__ import annotations

import argparse
from collections import Counter
import ctypes
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from glimmer15 import GEOM, GEOM_ROOT, LOCK, atomic_replace, json_write

ROOT = Path(__file__).resolve().parents[1]
LAYER_RE = re.compile(r"^blk\.(\d+)\.(.+)\Z")

INKLING2_BPE_PRE_HASH = "5635e1c8d621dff7b4825f41f2f97b6ceb39bcf2d5c541db28577080d6efd5e5"

# GGML enum values matching ggml.h in pinned llama.cpp-0a1ef309cdbb9f2024f58a38fb4c42352c5db569
GGML_TYPE_IDS: dict[str, int] = {
    "F32": 0,
    "F16": 1,
    "Q8_0": 8,
    "IQ2_XXS": 16,
    "IQ2_XS": 17,
    "IQ3_XXS": 18,
    "IQ1_S": 19,
    "IQ4_NL": 20,
    "IQ3_S": 21,
    "IQ2_S": 22,
    "IQ4_XS": 23,
    "BF16": 30,
}

# (block_elements, block_bytes)
QUANT_BLOCK_TRAITS: dict[str, tuple[int, int]] = {
    "F32": (1, 4),
    "BF16": (1, 2),
    "Q8_0": (32, 34),
    "IQ4_XS": (256, 136),
    "IQ3_XXS": (256, 98),
    "IQ2_S": (256, 82),
    "IQ2_XS": (256, 74),
}

PS5_VULKAN_MAX_BANK_BYTES = 1987 * 1024 * 1024  # 2,083,520,512 B (< 2.00 GiB RADV cap)
PS5_QUALIFIED_RESIDENT_CEILING_BYTES = 8755059098  # 8.1538 GiB


def file_sha256(path: Path, deadline: float | None = None) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Host file verification deadline exceeded")
            block = stream.read(8 << 20)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def file_record(path: Path) -> dict:
    p = Path(path).resolve()
    return {"path": str(p), "bytes": p.stat().st_size, "sha256": file_sha256(p)}


def find_host_clang(explicit: Path | None = None) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"Explicit clang not found: {explicit}")
        return explicit.resolve()
    for name in ("clang", "gcc"):
        which = shutil.which(name)
        if which:
            return Path(which).resolve()
    candidates = [
        Path.home() / "ps5-ai/toolchain/msys-clang64/clang64/bin/clang.exe",
        Path.home() / "ps5-ai/toolchain/llvm-mingw-20261006-ucrt-x86_64/bin/clang.exe",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError("Host C compiler not found; pass --clang")


def _unload_cdll(lib) -> None:
    if os.name == "nt" and lib is not None:
        handle = getattr(lib, "_handle", None)
        if handle:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.FreeLibrary.argtypes = [ctypes.c_void_p]
            k32.FreeLibrary(ctypes.c_void_p(handle))


def tensor_byte_size(shape_ggml: list[int], qtype: str) -> int:
    blk_elems, blk_bytes = QUANT_BLOCK_TRAITS[qtype]
    inner = int(shape_ggml[0])
    if inner % blk_elems != 0:
        raise ValueError(f"Inner dimension {inner} is not divisible by {qtype} block size {blk_elems}")
    rows = math.prod(int(x) for x in shape_ggml[1:]) if len(shape_ggml) > 1 else 1
    return rows * (inner // blk_elems) * blk_bytes


def classify_profile_b_tensor(name: str) -> tuple[str, str]:
    """Return (qtype, placement) for every tensor in Muse-Glimmer-1.5-30B Profile B."""
    if name == "token_embd.weight":
        return ("Q8_0", "mapped_embeddings")
    if name == "output.weight":
        return ("IQ3_XXS", "device_weights")
    if name == "output_norm.weight":
        return ("F32", "device_weights")

    m = LAYER_RE.match(name)
    if not m:
        raise ValueError(f"Unrecognized Muse Glimmer 1.5 GGUF tensor name: {name}")
    layer = int(m.group(1))
    suffix = m.group(2)
    if not (0 <= layer < int(GEOM["num_hidden_layers"])):
        raise ValueError(f"Layer index out of bounds [0, 51]: {name}")

    if suffix in (
        "attn_norm.weight",
        "attn_q_norm.weight",
        "attn_k_norm.weight",
        "post_attention_norm.weight",
        "ffn_norm.weight",
        "post_ffw_norm.weight",
    ):
        return ("F32", "device_weights")

    is_global_attn = ((layer + 1) % 4) == 0
    if suffix in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight", "attn_output.weight"):
        return ("IQ4_XS" if is_global_attn else "IQ3_XXS", "device_weights")

    is_edge_ffn = layer < 4 or layer >= 48
    if suffix in ("ffn_gate.weight", "ffn_up.weight"):
        return ("IQ2_S" if is_edge_ffn else "IQ2_XS", "device_weights")
    if suffix == "ffn_down.weight":
        return ("IQ3_XXS" if is_edge_ffn else "IQ2_XS", "device_weights")

    raise ValueError(f"Unhandled Muse Glimmer 1.5 block tensor: {name}")


def build_canonical_731_tensor_inventory() -> dict[str, dict]:
    """Construct the exact 731-tensor GGML shape & Profile B byte inventory."""
    d_model = int(GEOM["hidden_size"])          # 6656
    d_ff = int(GEOM["intermediate_size"])       # 19968
    n_vocab = int(GEOM["vocab_size"])           # 202048
    n_layers = int(GEOM["num_hidden_layers"])   # 52
    n_head = int(GEOM["num_attention_heads"])   # 32
    n_kv = int(GEOM["num_key_value_heads"])     # 2
    d_head = int(GEOM["head_dim"])              # 128

    raw_specs: list[tuple[str, list[int]]] = [
        ("token_embd.weight", [d_model, n_vocab]),
    ]
    for il in range(n_layers):
        raw_specs.extend([
            (f"blk.{il}.attn_norm.weight", [d_model]),
            (f"blk.{il}.attn_q.weight", [d_model, n_head * d_head]),
            (f"blk.{il}.attn_k.weight", [d_model, n_kv * d_head]),
            (f"blk.{il}.attn_v.weight", [d_model, n_kv * d_head]),
            (f"blk.{il}.attn_gate.weight", [d_model, n_head * d_head]),
            (f"blk.{il}.attn_output.weight", [n_head * d_head, d_model]),
            (f"blk.{il}.attn_q_norm.weight", [d_head]),
            (f"blk.{il}.attn_k_norm.weight", [d_head]),
            (f"blk.{il}.post_attention_norm.weight", [d_model]),
            (f"blk.{il}.ffn_norm.weight", [d_model]),
            (f"blk.{il}.ffn_gate.weight", [d_model, d_ff]),
            (f"blk.{il}.ffn_up.weight", [d_model, d_ff]),
            (f"blk.{il}.ffn_down.weight", [d_ff, d_model]),
            (f"blk.{il}.post_ffw_norm.weight", [d_model]),
        ])
    raw_specs.extend([
        ("output_norm.weight", [d_model]),
        ("output.weight", [d_model, n_vocab]),
    ])

    inventory: dict[str, dict] = {}
    for name, shape_ggml in raw_specs:
        qtype, place = classify_profile_b_tensor(name)
        bf16_type = "F32" if qtype == "F32" else "BF16"
        inventory[name] = {
            "shape": shape_ggml,
            "bf16_ref_type": bf16_type,
            "bf16_ref_bytes": tensor_byte_size(shape_ggml, bf16_type),
            "profile_b_type": qtype,
            "profile_b_bytes": tensor_byte_size(shape_ggml, qtype),
            "placement": place,
        }
    return inventory


def pack_into_ps5_direct_banks(
    inventory: dict[str, dict],
    max_bank_bytes: int = PS5_VULKAN_MAX_BANK_BYTES,
    alignment: int = 256,
) -> list[dict]:
    """Suballocate all 730 GPU Direct-RAM tensors into <= 1.987 GiB PS5 Vulkan banks."""
    banks: list[dict] = []
    cur_bytes = 0
    cur_tensors: list[str] = []
    for name, row in inventory.items():
        if row["placement"] != "device_weights":
            continue
        tbytes = int(row["profile_b_bytes"])
        aligned = (tbytes + alignment - 1) & ~(alignment - 1)
        if aligned > max_bank_bytes:
            raise ValueError(f"Single tensor {name} ({aligned} B) exceeds PS5 1.987 GiB bank limit")
        if cur_bytes + aligned > max_bank_bytes and cur_tensors:
            banks.append({
                "bank_index": len(banks),
                "bytes": cur_bytes,
                "tensor_count": len(cur_tensors),
                "first_tensor": cur_tensors[0],
                "last_tensor": cur_tensors[-1],
            })
            cur_bytes = 0
            cur_tensors = []
        cur_bytes += aligned
        cur_tensors.append(name)
    if cur_tensors:
        banks.append({
            "bank_index": len(banks),
            "bytes": cur_bytes,
            "tensor_count": len(cur_tensors),
            "first_tensor": cur_tensors[0],
            "last_tensor": cur_tensors[-1],
        })
    return banks


def price_iswa_q8_kv_bytes(context_tokens: int, swa_ring_slots: int = 2560) -> dict:
    """Price Muse Glimmer 1.5 3:1 ISWA Q8_0 KV cache bytes (544 B/tok/layer)."""
    bytes_per_tok_layer = 2 * 2 * (128 // 32) * 34  # K+V, 2 KV heads, 4 Q8_0 blocks/head
    swa_slots = min(context_tokens, swa_ring_slots)
    swa_bytes = 39 * swa_slots * bytes_per_tok_layer
    global_bytes = 13 * context_tokens * bytes_per_tok_layer
    return {
        "context_tokens": context_tokens,
        "swa_ring_slots": swa_slots,
        "bytes_per_token_per_layer": bytes_per_tok_layer,
        "swa_39_layers_bytes": swa_bytes,
        "global_13_layers_bytes": global_bytes,
        "total_kv_bytes": swa_bytes + global_bytes,
    }


def compile_encoders(
    out_dir: Path,
    llama_src_dir: Path,
    clang_path: Path | None = None,
) -> dict:
    """Compile and self-test the deterministic upstream ggml-quants.c host shared library."""
    clang = find_host_clang(clang_path)
    llama_src = llama_src_dir.resolve()
    quants_c = llama_src / "ggml/src/ggml-quants.c"
    bridge_c = ROOT / "tools/glimmer15_host_quantizers.c"
    if not quants_c.is_file():
        raise FileNotFoundError(f"Pinned upstream ggml-quants.c not found: {quants_c}")

    out_dir = out_dir.resolve()
    if ROOT in out_dir.parents or out_dir == ROOT:
        raise ValueError("Encoder build directory must reside outside the Git repository")
    out_dir.mkdir(parents=True, exist_ok=True)

    dll_name = "glimmer15_host_quantizers.dll" if os.name == "nt" else "libglimmer15_host_quantizers.so"
    dll_path = out_dir / dll_name
    cmd = [
        str(clang),
        "-O3",
        "-shared",
        *(["-Wl,--export-all-symbols"] if os.name == "nt" else ["-fPIC", "-Wl,--no-undefined"]),
        f"-I{llama_src / 'ggml/include'}",
        f"-I{llama_src / 'ggml/src'}",
        f"-I{llama_src / 'ggml/src/ggml-cpu'}",
        str(bridge_c),
        str(quants_c),
        "-lm",
        *([] if os.name == "nt" else ["-lpthread"]),
        "-o",
        str(dll_path),
    ]
    env = os.environ.copy()
    env["PATH"] = str(clang.parent) + os.pathsep + env.get("PATH", "")
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Glimmer 1.5 encoder compilation failed:\n{res.stdout}\n{res.stderr}")

    lib = ctypes.CDLL(str(dll_path))
    lib.glimmer15_quantizers_init.argtypes = []
    lib.glimmer15_quantizers_init.restype = ctypes.c_int
    lib.glimmer15_quantize_f32_rows.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    lib.glimmer15_quantize_f32_rows.restype = ctypes.c_size_t
    lib.glimmer15_dequantize_row.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
    ]
    lib.glimmer15_dequantize_row.restype = ctypes.c_int

    if lib.glimmer15_quantizers_init() != 0:
        raise RuntimeError("glimmer15_quantizers_init failed")

    # Deterministic 512-element non-trivial smooth test wave + synthetic imatrix
    n = 512
    src_vals = [math.sin(i * 0.137) * 0.75 + math.cos(i * 0.053) * 0.25 for i in range(n)]
    imat_vals = [1.0 + (i % 17) * 0.25 for i in range(n)]
    c_src = (ctypes.c_float * n)(*src_vals)
    c_imat = (ctypes.c_float * n)(*imat_vals)
    norm_src = math.sqrt(sum(v * v for v in src_vals))

    self_test_metrics: dict[str, dict] = {}
    for qname, min_cos in (
        ("Q8_0", 0.9995),
        ("IQ4_XS", 0.990),
        ("IQ3_XXS", 0.970),
        ("IQ2_S", 0.920),
        ("IQ2_XS", 0.910),
    ):
        qid = GGML_TYPE_IDS[qname]
        expected_bytes = tensor_byte_size([n], qname)
        qbuf = (ctypes.c_uint8 * expected_bytes)()
        deq = (ctypes.c_float * n)()
        written = lib.glimmer15_quantize_f32_rows(qid, c_src, qbuf, 1, n, c_imat)
        if int(written) != expected_bytes:
            raise RuntimeError(f"Self-test byte mismatch for {qname}: {written} != {expected_bytes}")
        if lib.glimmer15_dequantize_row(qid, qbuf, deq, n) != 0:
            raise RuntimeError(f"Self-test dequantize failed for {qname}")
        dot = sum(src_vals[i] * float(deq[i]) for i in range(n))
        norm_deq = math.sqrt(sum(float(deq[i]) ** 2 for i in range(n)))
        cosine = dot / (norm_src * norm_deq) if norm_deq > 0 else 0.0
        if cosine < min_cos:
            raise RuntimeError(f"Self-test cosine similarity too low for {qname}: {cosine:.6f} < {min_cos}")
        self_test_metrics[qname] = {
            "bytes_512": expected_bytes,
            "cosine_similarity": round(cosine, 6),
        }

    _unload_cdll(lib)
    del lib
    gc.collect()

    receipt = {
        "schema": "ps5-glimmer15-host-encoders-v1",
        "compiler": str(clang),
        "library": file_record(dll_path),
        "sources": {
            bridge_c.name: file_record(bridge_c),
            "ggml-quants.c": file_record(quants_c),
        },
        "self_test_passed": True,
        "self_test_metrics": self_test_metrics,
        "PS5_operations": 0,
    }
    json_write(out_dir / "encoders-receipt.json", receipt)
    return receipt


def load_upstream_converter(upstream_dir: Path):
    upstream_dir = upstream_dir.resolve()
    if not (upstream_dir / "conversion/muse_glimmer.py").is_file():
        raise FileNotFoundError(f"Pinned upstream llama.cpp tree missing conversion/muse_glimmer.py at {upstream_dir}")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    for p in (str(upstream_dir / "gguf-py"), str(upstream_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import gguf
    import conversion
    from conversion.base import ModelBase
    from conversion.muse_glimmer import MuseGlimmerModel

    class MuseGlimmer15AdapterModel(MuseGlimmerModel):
        """In-memory adapter adding inkling2 BPE pre-tokenizer detection without mutating llama.cpp."""

        model_arch = MuseGlimmerModel.model_arch

        def get_vocab_base_pre(self, tokenizer) -> str:
            try:
                return super().get_vocab_base_pre(tokenizer)
            except NotImplementedError:
                chash = self.get_vocab_base_pre_hash(tokenizer)
                if chash == INKLING2_BPE_PRE_HASH:
                    return "inkling2"
                raise

        def get_vocab_base_pre_hash(self, tokenizer) -> str:
            # Mirror TextModel.get_vocab_base_pre token probing hash if needed
            from hashlib import sha256
            chktxt = "\n \n\n \n\n\n \t \t\t \t\n  \n   \n    \n     \n🚀 (normal) 😶\u200d🌫️ (multiple emojis concatenated) ✅ 🦙🦙 3 33 333 3333 33333 333333 3333333 33333333 3.3 3..3 3...3 កាន់តែពិសេសអាច😁 ?我想在apple工作1314151天～ ------======= нещо на Български ''''''``````\"\"\"\"......!!!!!!?????? I've been 'told he's there, 'RE you sure? 'M not sure I'll make it, 'D you like some tea? We'Ve a'lL"
            chktok = tokenizer.encode(chktxt)
            return sha256(str(chktok).encode()).hexdigest()

    conversion.TEXT_MODEL_MAP["MuseGlimmerForConditionalGeneration"] = "muse_glimmer"
    ModelBase.register("MuseGlimmerForConditionalGeneration")(MuseGlimmer15AdapterModel)
    return gguf, MuseGlimmer15AdapterModel


def audit_plan(
    *,
    out_path: Path | None = None,
    cache: Path | None = None,
) -> dict:
    """Audit exact 731-tensor Profile B memory, 5-bank Direct-RAM layout, and ISWA KV pricing."""
    inventory = build_canonical_731_tensor_inventory()
    if len(inventory) != 731:
        raise ValueError(f"Expected 731 tensors in Muse-Glimmer-1.5-30B GGUF, got {len(inventory)}")

    banks = pack_into_ps5_direct_banks(inventory)
    if len(banks) != 5:
        raise ValueError(f"Expected 5 PS5 Direct-RAM banks (<= 1.987 GiB each), got {len(banks)}")

    by_placement_bf16 = Counter()
    by_placement_profb = Counter()
    by_qtype_counts = Counter()
    by_qtype_bytes = Counter()
    largest_gpu_tensor_name = ""
    largest_gpu_tensor_bytes = 0

    for name, row in inventory.items():
        by_placement_bf16[row["placement"]] += row["bf16_ref_bytes"]
        by_placement_profb[row["placement"]] += row["profile_b_bytes"]
        by_qtype_counts[row["profile_b_type"]] += 1
        by_qtype_bytes[row["profile_b_type"]] += row["profile_b_bytes"]
        if row["placement"] == "device_weights" and row["profile_b_bytes"] > largest_gpu_tensor_bytes:
            largest_gpu_tensor_bytes = row["profile_b_bytes"]
            largest_gpu_tensor_name = name

    expected_profb = GEOM_ROOT["profile_b_resident"]
    if by_placement_profb["device_weights"] != int(expected_profb["gpu_resident_bytes"]):
        raise ValueError(
            f"GPU resident weight byte mismatch: {by_placement_profb['device_weights']} != {expected_profb['gpu_resident_bytes']}"
        )
    if by_placement_profb["mapped_embeddings"] != int(expected_profb["ssd_token_embd_bytes"]):
        raise ValueError(
            f"SSD token_embd Q8_0 byte mismatch: {by_placement_profb['mapped_embeddings']} != {expected_profb['ssd_token_embd_bytes']}"
        )
    if by_placement_profb["device_weights"] >= PS5_QUALIFIED_RESIDENT_CEILING_BYTES:
        raise ValueError("Profile B GPU resident weights exceed PS5 qualified Direct-RAM ceiling")
    if largest_gpu_tensor_bytes >= PS5_VULKAN_MAX_BANK_BYTES:
        raise ValueError("Largest resident tensor exceeds PS5 1.987 GiB single-buffer limit")

    checkpoint_verified = False
    if cache is not None and (cache / "metadata/checkpoint.json").is_file():
        manifest = json.loads((cache / "metadata/checkpoint.json").read_text(encoding="utf-8"))
        if manifest.get("revision") != LOCK["model"]["revision"]:
            raise ValueError("Cached checkpoint revision differs from dependencies.lock.json")
        checkpoint_verified = True

    kv_16k = price_iswa_q8_kv_bytes(16384)
    kv_32k = price_iswa_q8_kv_bytes(32768)
    kv_64k = price_iswa_q8_kv_bytes(65536)

    plan = {
        "schema": "ps5-glimmer15-conversion-plan-v1",
        "original_repository": LOCK["model"]["repository"],
        "original_revision": LOCK["model"]["revision"],
        "imatrix_repository": LOCK["model"]["imatrix_source_repository"],
        "imatrix_revision": LOCK["model"]["imatrix_source_revision"],
        "trunk_layers": int(GEOM["num_hidden_layers"]),
        "swa_layers": int(GEOM["swa_layers"]),
        "global_layers": int(GEOM["global_layers"]),
        "tensor_count": len(inventory),
        "gpu_resident_tensors": sum(1 for r in inventory.values() if r["placement"] == "device_weights"),
        "ssd_mapped_tensors": sum(1 for r in inventory.values() if r["placement"] == "mapped_embeddings"),
        "footprint_bf16_reference_bytes": dict(by_placement_bf16),
        "footprint_profile_b_bytes": dict(by_placement_profb),
        "total_profile_b_model_bytes": sum(by_placement_profb.values()),
        "profile_b_quant_counts": dict(by_qtype_counts),
        "profile_b_quant_bytes": dict(by_qtype_bytes),
        "largest_gpu_tensor": {
            "name": largest_gpu_tensor_name,
            "bytes": largest_gpu_tensor_bytes,
        },
        "direct_ram_banks": banks,
        "iswa_q8_0_kv_pricing": {
            "ctx_16384": kv_16k,
            "ctx_32768": kv_32k,
            "ctx_65536": kv_64k,
        },
        "checkpoint_metadata_cross_checked": checkpoint_verified,
        "tensors": inventory,
        "PS5_operations": 0,
    }
    plan["tensor_layout_sha256"] = hashlib.sha256(
        json.dumps(inventory, sort_keys=True).encode("utf-8")
    ).hexdigest()

    if out_path is not None:
        resolved_out = out_path.resolve()
        if ROOT in resolved_out.parents or resolved_out == ROOT:
            raise ValueError("Audit plan output must reside outside the Git repository")
        json_write(resolved_out, plan)
    elif cache is not None:
        resolved_cache = cache.resolve()
        if ROOT in resolved_cache.parents or resolved_cache == ROOT:
            raise ValueError("Cache directory must reside outside the Git repository")
        json_write(resolved_cache / "metadata/conversion-plan.json", plan)

    return plan


def load_imatrix_gguf(imatrix_path: Path, upstream_dir: Path) -> dict[str, "object"]:
    """Load llama.cpp GGUF importance matrix (<tensor>.in_sum2 / <tensor>.counts) into float32 vectors."""
    import numpy as np

    gguf_py = str(upstream_dir.resolve() / "gguf-py")
    if gguf_py not in sys.path:
        sys.path.insert(0, gguf_py)
    import gguf

    reader = gguf.GGUFReader(str(imatrix_path.resolve()), "r")
    sums_map: dict[str, np.ndarray] = {}
    counts_map: dict[str, np.ndarray] = {}
    try:
        for t in reader.tensors:
            if t.name.endswith(".in_sum2"):
                base = t.name[: -len(".in_sum2")]
                sums_map[base] = np.array(t.data, dtype=np.float32, copy=True).reshape(-1)
            elif t.name.endswith(".counts"):
                base = t.name[: -len(".counts")]
                counts_map[base] = np.array(t.data, dtype=np.float32, copy=True).reshape(-1)
    finally:
        mm = getattr(getattr(reader, "data", None), "_mmap", None)
        if mm is not None:
            mm.close()

    imatrix_vectors: dict[str, np.ndarray] = {}
    for base, sums in sums_map.items():
        cnts = counts_map.get(base)
        if cnts is None or cnts.size == 0:
            continue
        ncounts = int(cnts.size)
        ne0 = int(sums.size) // ncounts
        out = np.ones(int(sums.size), dtype=np.float32)
        for j in range(ncounts):
            c = float(cnts[j])
            if c > 0.0:
                out[j * ne0 : (j + 1) * ne0] = sums[j * ne0 : (j + 1) * ne0] / c
        imatrix_vectors[base] = np.ascontiguousarray(out, dtype=np.float32)
    return imatrix_vectors


def convert_bf16(cache: Path, upstream_dir: Path, out_dir: Path) -> dict:
    """Convert downloaded HF BF16 safetensors shards into reference BF16 GGUF splits."""
    cache = cache.resolve()
    out_dir = out_dir.resolve()
    if ROOT in out_dir.parents or out_dir == ROOT:
        raise ValueError("BF16 conversion output directory must reside outside the Git repository")
    manifest = json.loads((cache / "metadata/checkpoint.json").read_text(encoding="utf-8"))
    text_shards = {
        row["file"]
        for tname, row in manifest["tensors"].items()
        if not tname.startswith(("vision_tower.", "multi_modal_projector."))
    }
    missing = [s for s in sorted(text_shards) if not (cache / "model" / s).is_file()]
    if missing:
        raise FileNotFoundError(f"Cannot convert BF16: {len(missing)} text safetensors shards missing: {missing[:3]}")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError("BF16 conversion output directory must be new or empty")
    out_dir.mkdir(parents=True, exist_ok=True)

    load_upstream_converter(upstream_dir)
    import convert_hf_to_gguf

    saved_argv = list(sys.argv)
    try:
        sys.argv = [
            str(upstream_dir / "convert_hf_to_gguf.py"),
            str(cache / "model"),
            "--outtype",
            "bf16",
            "--outfile",
            str(out_dir / "muse-glimmer-1.5-30b-bf16.gguf"),
            "--split-max-size",
            "4G",
        ]
        convert_hf_to_gguf.main()
    finally:
        sys.argv = saved_argv

    splits = sorted(out_dir.glob("muse-glimmer-1.5-30b-bf16*.gguf"))
    if not splits:
        raise RuntimeError("convert_hf_to_gguf produced no BF16 GGUF output files")
    files = [{"path": p.name, "bytes": p.stat().st_size, "sha256": file_sha256(p)} for p in splits]
    receipt = {
        "schema": "ps5-glimmer15-bf16-conversion-v1",
        "original_revision": LOCK["model"]["revision"],
        "converter_revision": LOCK["llama_cpp"]["revision"],
        "outtype": "bf16",
        "console_access": False,
        "learned_inference_performed": False,
        "files": files,
        "mapped_file_bytes": sum(f["bytes"] for f in files),
        "PS5_operations": 0,
    }
    json_write(out_dir / "bf16-receipt.json", receipt)
    return receipt


def pack_profile(
    *,
    source_gguf_paths: list[Path],
    upstream_dir: Path,
    encoders_dir: Path,
    out_dir: Path,
    profile: str = "profile_b_resident",
    imatrix_path: Path | None = None,
    split_max_bytes: int = 3800 * 1024 * 1024,
    allow_synthetic_subset: bool = False,
) -> dict:
    """Quantize and pack BF16/F32 GGUF input(s) into standalone PS5 Profile B GGUF splits + model-receipt.json."""
    import numpy as np

    if profile != "profile_b_resident":
        raise ValueError(f"Unsupported PS5-MuseGlimmer-1.5 profile: {profile}")
    out_dir = out_dir.resolve()
    if ROOT in out_dir.parents or out_dir == ROOT:
        raise ValueError("Packed output directory must reside outside the Git repository")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError("Packed output directory must be new or empty")
    out_dir.mkdir(parents=True, exist_ok=True)

    gguf_py = str(upstream_dir.resolve() / "gguf-py")
    if gguf_py not in sys.path:
        sys.path.insert(0, gguf_py)
    import gguf

    dll_name = "glimmer15_host_quantizers.dll" if os.name == "nt" else "libglimmer15_host_quantizers.so"
    dll_path = encoders_dir.resolve() / dll_name
    if not dll_path.is_file():
        compile_encoders(encoders_dir.resolve(), upstream_dir.resolve())

    imatrix_map = load_imatrix_gguf(imatrix_path, upstream_dir) if imatrix_path is not None else {}

    lib = ctypes.CDLL(str(dll_path))
    lib.glimmer15_quantizers_init.argtypes = []
    lib.glimmer15_quantizers_init.restype = ctypes.c_int
    lib.glimmer15_quantize_f32_rows.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    lib.glimmer15_quantize_f32_rows.restype = ctypes.c_size_t
    lib.glimmer15_quantize_bf16_rows.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    lib.glimmer15_quantize_bf16_rows.restype = ctypes.c_size_t
    lib.glimmer15_quantizers_init()

    # Copy KV metadata from the first GGUF split and quantize every tensor into Profile B types.
    readers = [gguf.GGUFReader(str(p.resolve()), "r") for p in source_gguf_paths]
    packed_tensors: list[tuple[str, list[int], str, np.ndarray]] = []
    kv_entries: list[tuple[str, object, object, object]] = []
    try:
        first_reader = readers[0]
        for field in first_reader.fields.values():
            if field.name.startswith("GGUF.") or field.name.startswith("split."):
                continue
            copied_parts = [np.array(part, copy=True) for part in field.parts]
            kv_entries.append((field.name, list(field.types), copied_parts, list(field.data)))

        for rdr in readers:
            for t in rdr.tensors:
                qtype, _ = classify_profile_b_tensor(t.name)
                ggml_shape = [int(x) for x in t.shape]  # GGUFReader.tensors[i].shape is [ne0, ne1, ...]
                n_per_row = int(ggml_shape[0])
                nrows = math.prod(int(x) for x in ggml_shape[1:]) if len(ggml_shape) > 1 else 1
                expected_bytes = tensor_byte_size(ggml_shape, qtype)

                raw_arr = np.array(t.data, copy=True, order="C")
                if qtype == "F32":
                    if int(t.tensor_type) == GGML_TYPE_IDS["F32"]:
                        f32_arr = np.ascontiguousarray(raw_arr.view(np.float32).reshape(-1))
                    elif int(t.tensor_type) == GGML_TYPE_IDS["BF16"]:
                        u32 = raw_arr.view(np.uint16).astype(np.uint32) << 16
                        f32_arr = np.ascontiguousarray(u32.view(np.float32).reshape(-1))
                    else:
                        raise ValueError(f"Expected F32 or BF16 source for norm {t.name}, got {t.tensor_type}")
                    q_arr = f32_arr.view(np.uint8)
                else:
                    imat_vec = imatrix_map.get(t.name)
                    imat_ptr = (
                        imat_vec.ctypes.data_as(ctypes.c_void_p)
                        if (imat_vec is not None and imat_vec.size == n_per_row)
                        else None
                    )
                    q_out = np.empty(expected_bytes, dtype=np.uint8)
                    qid = GGML_TYPE_IDS[qtype]
                    if int(t.tensor_type) == GGML_TYPE_IDS["BF16"]:
                        u16 = np.ascontiguousarray(raw_arr.view(np.uint16).reshape(-1))
                        written = lib.glimmer15_quantize_bf16_rows(
                            qid,
                            u16.ctypes.data_as(ctypes.c_void_p),
                            q_out.ctypes.data_as(ctypes.c_void_p),
                            nrows,
                            n_per_row,
                            imat_ptr,
                        )
                    elif int(t.tensor_type) == GGML_TYPE_IDS["F32"]:
                        f32 = np.ascontiguousarray(raw_arr.view(np.float32).reshape(-1))
                        written = lib.glimmer15_quantize_f32_rows(
                            qid,
                            f32.ctypes.data_as(ctypes.c_void_p),
                            q_out.ctypes.data_as(ctypes.c_void_p),
                            nrows,
                            n_per_row,
                            imat_ptr,
                        )
                    else:
                        raise ValueError(f"Expected BF16 or F32 input tensor for {t.name}, got {t.tensor_type}")
                    if int(written) != expected_bytes:
                        raise RuntimeError(f"Quantizer output size mismatch for {t.name}: {written} != {expected_bytes}")
                    q_arr = q_out

                if int(q_arr.nbytes) != expected_bytes:
                    raise RuntimeError(f"Packed byte mismatch for {t.name}: {q_arr.nbytes} != {expected_bytes}")
                packed_tensors.append((t.name, ggml_shape, qtype, q_arr))
    finally:
        for rdr in readers:
            mm = getattr(getattr(rdr, "data", None), "_mmap", None)
            if mm is not None:
                mm.close()
        _unload_cdll(lib)
        del lib
        gc.collect()

    if not allow_synthetic_subset and len(packed_tensors) != 731:
        raise ValueError(f"Full Muse-Glimmer-1.5-30B Profile B pack requires 731 tensors, got {len(packed_tensors)}")

    # Group tensors into bounded logical GGUF splits (<= split_max_bytes each),
    # placing token_embd.weight in the final dedicated embedding split when >1 tensor exists.
    gpu_items = [item for item in packed_tensors if item[0] != "token_embd.weight"]
    emb_items = [item for item in packed_tensors if item[0] == "token_embd.weight"]

    splits_tensors: list[list[tuple[str, list[int], str, np.ndarray]]] = []
    cur_group: list[tuple[str, list[int], str, np.ndarray]] = []
    cur_bytes = 0
    for item in gpu_items:
        nb = int(item[3].nbytes)
        if cur_group and cur_bytes + nb > split_max_bytes:
            splits_tensors.append(cur_group)
            cur_group = []
            cur_bytes = 0
        cur_group.append(item)
        cur_bytes += nb
    if cur_group:
        splits_tensors.append(cur_group)
    if emb_items:
        splits_tensors.append(emb_items)

    n_splits = len(splits_tensors)
    total_tensors_count = len(packed_tensors)
    out_files_records: list[dict] = []
    manifest_tensors: list[dict] = []

    gguf_qtype_enum = {
        "F32": gguf.GGMLQuantizationType.F32,
        "BF16": gguf.GGMLQuantizationType.BF16,
        "Q8_0": gguf.GGMLQuantizationType.Q8_0,
        "IQ4_XS": gguf.GGMLQuantizationType.IQ4_XS,
        "IQ3_XXS": gguf.GGMLQuantizationType.IQ3_XXS,
        "IQ2_S": gguf.GGMLQuantizationType.IQ2_S,
        "IQ2_XS": gguf.GGMLQuantizationType.IQ2_XS,
    }

    def _replay_kv(writer, kv_list):
        for fname, ftypes, fparts, fdata in kv_list:
            if fname == "general.architecture":
                continue
            t0 = ftypes[0]
            if t0 == gguf.GGUFValueType.UINT32:
                writer.add_uint32(fname, int(fparts[fdata[0]][0]))
            elif t0 == gguf.GGUFValueType.INT32:
                writer.add_int32(fname, int(fparts[fdata[0]][0]))
            elif t0 == gguf.GGUFValueType.FLOAT32:
                writer.add_float32(fname, float(fparts[fdata[0]][0]))
            elif t0 == gguf.GGUFValueType.BOOL:
                writer.add_bool(fname, bool(fparts[fdata[0]][0]))
            elif t0 == gguf.GGUFValueType.UINT64:
                writer.add_uint64(fname, int(fparts[fdata[0]][0]))
            elif t0 == gguf.GGUFValueType.INT64:
                writer.add_int64(fname, int(fparts[fdata[0]][0]))
            elif t0 == gguf.GGUFValueType.STRING:
                writer.add_string(fname, bytes(fparts[fdata[0]]).decode("utf-8"))
            elif t0 == gguf.GGUFValueType.ARRAY:
                sub = ftypes[1]
                if sub == gguf.GGUFValueType.STRING:
                    vals = [bytes(fparts[idx]).decode("utf-8") for idx in fdata]
                elif sub == gguf.GGUFValueType.BOOL:
                    vals = [bool(fparts[idx][0]) for idx in fdata]
                elif sub in (gguf.GGUFValueType.FLOAT32, gguf.GGUFValueType.FLOAT64):
                    vals = [float(fparts[idx][0]) for idx in fdata]
                else:
                    vals = [int(fparts[idx][0]) for idx in fdata]
                writer.add_array(fname, vals)

    for split_idx, group in enumerate(splits_tensors):
        if n_splits == 1:
            fname = "muse-glimmer-1.5-30b-profile-b.gguf"
        else:
            fname = f"muse-glimmer-1.5-30b-profile-b-{split_idx + 1:05d}-of-{n_splits:05d}.gguf"
        fpath = out_dir / fname
        writer = gguf.GGUFWriter(str(fpath), arch="muse-glimmer")
        if split_idx == 0:
            _replay_kv(writer, kv_entries)
        if n_splits > 1:
            writer.add_uint16("split.no", split_idx)
            writer.add_uint16("split.count", n_splits)
            writer.add_int32("split.tensors.count", total_tensors_count)

        for tname, ggml_shape, qtype, q_arr in group:
            if qtype == "F32":
                f32_view = q_arr.view(np.float32).reshape(tuple(reversed(ggml_shape)))
                writer.add_tensor(tname, f32_view)
            else:
                outer_dims = tuple(reversed(ggml_shape[1:]))
                np_byte_view = q_arr.reshape((*outer_dims, -1)) if outer_dims else q_arr.reshape((-1,))
                writer.add_tensor(
                    tname,
                    np_byte_view,
                    raw_dtype=gguf_qtype_enum[qtype],
                )
            manifest_tensors.append({
                "name": tname,
                "type": qtype,
                "shape": ggml_shape,
                "bytes": int(q_arr.nbytes),
                "split": fname,
            })

        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

        out_files_records.append({
            "path": fname,
            "bytes": fpath.stat().st_size,
            "sha256": file_sha256(fpath),
        })

    mapped_total = sum(r["bytes"] for r in out_files_records)
    receipt = {
        "schema": "ps5-glimmer15-profile-conversion-v1",
        "profile": profile,
        "original_repository": LOCK["model"]["repository"],
        "original_revision": LOCK["model"]["revision"],
        "converter_revision": LOCK["llama_cpp"]["revision"],
        "imatrix_used": bool(imatrix_map),
        "embd_shard_magic": GEOM_ROOT["ps5_memory_and_cache_targets"]["embd_shard_magic"],
        "ssd_prefix_magic": GEOM_ROOT["ps5_memory_and_cache_targets"]["ssd_prefix_magic"],
        "token_embd_format": "Q8_0",
        "trunk_layers": int(GEOM["num_hidden_layers"]),
        "gpu_resident_tensors": sum(1 for r in manifest_tensors if r["name"] != "token_embd.weight"),
        "learned_inference_performed": False,
        "completed": True,
        "files": out_files_records,
        "mapped_file_bytes": mapped_total,
        "tensor_count": len(manifest_tensors),
        "tensors": manifest_tensors,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "PS5_operations": 0,
    }
    json_write(out_dir / "model-receipt.json", receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_enc = sub.add_parser("compile-encoders", help="Compile and self-test upstream ggml-quants.c host shared library")
    p_enc.add_argument("--llama-src", type=Path, required=True, help="Pinned upstream llama.cpp directory")
    p_enc.add_argument("--out", type=Path, required=True, help="External output directory outside Git")
    p_enc.add_argument("--clang", type=Path, default=None, help="Optional host C compiler path")

    p_aud = sub.add_parser("audit-plan", help="Audit 731-tensor / 5-bank PS5 Direct-RAM & ISWA KV memory pricing")
    p_aud.add_argument("--out", type=Path, default=None, help="Optional JSON plan output path outside Git")
    p_aud.add_argument("--cache", type=Path, default=None, help="Optional prepared checkpoint cache directory")

    p_bf16 = sub.add_parser("convert-bf16", help="Convert downloaded HF BF16 safetensors to BF16 GGUF splits")
    p_bf16.add_argument("--cache", type=Path, required=True, help="External model cache directory")
    p_bf16.add_argument("--llama-src", type=Path, required=True, help="Pinned upstream llama.cpp directory")
    p_bf16.add_argument("--out", type=Path, required=True, help="External output directory outside Git")

    p_pack = sub.add_parser("pack-profile", help="Quantize and pack standalone PS5 Profile B GGUF splits")
    p_pack.add_argument("--source-gguf", type=Path, nargs="+", required=True, help="Source BF16/F32 GGUF split(s)")
    p_pack.add_argument("--llama-src", type=Path, required=True, help="Pinned upstream llama.cpp directory")
    p_pack.add_argument("--encoders", type=Path, required=True, help="Compiled host encoders directory")
    p_pack.add_argument("--out", type=Path, required=True, help="External output directory outside Git")
    p_pack.add_argument("--imatrix", type=Path, default=None, help="Optional Unsloth calibration imatrix GGUF file")
    p_pack.add_argument("--profile", choices=("profile_b_resident",), default="profile_b_resident")

    args = parser.parse_args()
    if args.command == "compile-encoders":
        rec = compile_encoders(args.out, args.llama_src, args.clang)
        print(json.dumps(rec, indent=2), flush=True)
    elif args.command == "audit-plan":
        plan = audit_plan(out_path=args.out, cache=args.cache)
        summary = {k: v for k, v in plan.items() if k != "tensors"}
        print(json.dumps(summary, indent=2), flush=True)
    elif args.command == "convert-bf16":
        rec = convert_bf16(args.cache, args.llama_src, args.out)
        print(json.dumps(rec, indent=2), flush=True)
    elif args.command == "pack-profile":
        rec = pack_profile(
            source_gguf_paths=args.source_gguf,
            upstream_dir=args.llama_src,
            encoders_dir=args.encoders,
            out_dir=args.out,
            profile=args.profile,
            imatrix_path=args.imatrix,
        )
        summary = {k: v for k, v in rec.items() if k != "tensors"}
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

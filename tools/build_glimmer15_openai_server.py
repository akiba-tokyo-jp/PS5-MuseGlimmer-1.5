#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build standalone PS5-MuseGlimmer-1.5 (Title PPSA99195, :8088, muse-glimmer-1.5-30b)
OpenAI HTTP/SSE & ATEM/GBNF Tool-Calling Agent server SELF.

Supports:
  --profile profile_b_resident : 100% GDDR6 Direct-RAM resident 52-layer asymmetric imatrix
                                 trunk + SSD Q8_0 token_embd ImmutableRowCache + Wave64 IQ kernels

Zero PS5 console network connections or deployments occur in this module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import additional_shader_source
import build_openai_api_server as base
import checkpoint_trial_source
from driver_inputs import validate_driver
from driver_table_storage import audit_linked_storage
from native_driver import overlay_cold_tables_archive
import resident_shader_integrity

API_OVERLAY_HEADERS = (
    "bootstrap_journal_path.h",
    "first_generation_policy.h",
    "model_cpu_budget.h",
    "model_receipt.h",
    "resident_shader_integrity.h",
    "openai_server.h",
    "qwen_api_optim.h",
    "qwen4_mtp_vocab_mask.h",
    "llama_engine.h",
    "model_identity_namespace.h",
    "checkpoint_device_pool_trial.h",
    "completed_expert_routes.h",
    "decode_prefill_protection.h",
    "indexed_probation_policy.h",
    "device_buffer_budget.h",
    "immutable_row_cache.h",
    "predictive_model_geometry.h",
    "resident_weight_retention.h",
    "scheduler_slot_maps.h",
    "uma_stream_read.h",
    "vk_prefill_pipeline.h",
    "direct_gpu_bundle_io.h",
    "direct_gpu_bundle_io.inc",
    "ple_precast_fusion.h",
    "ple_precast_fusion.inc",
    "moe_residency_codec.h",
    "resident_output_q8_cache_reset.h",
    "resident_output_q8_profile.h",
    "resident_small_rows.inc",
    "expert_routing_experiment.h",
    "expert_routing_policy.h",
    "qwen_vk_fused_hooks.inc",
    "glimmer15_eagle_vulkan.inc",
    "glimmer15_eagle_shortlist_table.inc",
    "glimmer15_dflash2_vulkan.inc",
    "glimmer15_dual_pipeline.h",
)


def generate_glimmer15_mapped_source_reader_header(mapped_source_h_text: str) -> str:
    """Derive Glimmer15MappedSourceReader with O(1) range_hint_ lookup and 7,072B/13,312B ImmutableRowCache."""
    begin = mapped_source_h_text.index("class MappedSourceReader {")
    end = mapped_source_h_text.index("\n// The native provider allocates exactly one aligned window.", begin)
    body = re.sub(r"\bMappedSourceReader\b", "Glimmer15MappedSourceReader", mapped_source_h_text[begin:end])

    range_decl = "    struct Range { std::uintptr_t at; std::uint64_t bytes, offset; std::size_t file, owner; };"
    body = base._require_replace(body, range_decl, "", "glimmer15_reader_orig_range_decl")
    body, count = re.subn(r"std::find_if\(ranges_\.begin\(\),\s*ranges_\.end\(\),", "candidate_range(", body)
    if count != 9:
        raise ValueError(f"Expected 9 range lookup sites in mapped_source.h, found {count}")

    helper = "\n".join([
        "class Glimmer15MappedSourceReader {",
        "    struct Range { std::uintptr_t at; std::uint64_t bytes, offset; std::size_t file, owner; };",
        "    mutable std::atomic<std::size_t> range_hint_{SIZE_MAX};",
        "    mutable std::atomic<std::uint64_t> range_lookups_{0}, range_hint_hits_{0};",
        "    template <class Predicate>",
        "    std::vector<Range>::const_iterator candidate_range(Predicate matches) const {",
        "        range_lookups_.fetch_add(1, std::memory_order_relaxed);",
        "        if (Q2_reader_candidate_mode.load(std::memory_order_relaxed) == 1) {",
        "            const auto index = range_hint_.load(std::memory_order_relaxed);",
        "            if (index < ranges_.size() && matches(ranges_[index])) {",
        "                range_hint_hits_.fetch_add(1, std::memory_order_relaxed);",
        "                return ranges_.cbegin() + index;",
        "            }",
        "        }",
        "        const auto result = std::find_if(ranges_.cbegin(), ranges_.cend(), matches);",
        "        if (result != ranges_.cend()) {",
        "            range_hint_.store(std::size_t(result - ranges_.cbegin()), std::memory_order_relaxed);",
        "        }",
        "        return result;",
        "    }",
        "    qwen_app::ImmutableRowCache row_cache_;",
        "    bool row_cache_selected_ = true;",
    ])
    body = base._require_replace(body, "class Glimmer15MappedSourceReader {", helper, "glimmer15_reader_class_head")
    body = base._require_replace(
        body,
        "public:\n",
        "\n".join([
            "public:",
            "    std::array<std::uint64_t, 3> candidate_stats() const {",
            "        return {range_hint_hits_.load(std::memory_order_relaxed), range_lookups_.load(std::memory_order_relaxed), 0};",
            "    }",
            "    void select_row_cache(bool enabled, bool clear) {",
            "        require_completed_window();",
            "        if (clear) row_cache_.clear();",
            "        row_cache_selected_ = enabled;",
            "    }",
            "    std::array<std::uint64_t, 2> row_cache_stats() const { return row_cache_.stats(); }",
            '#include "resident_small_rows.inc"',
            "",
        ]),
        "glimmer15_reader_public_methods",
    )
    body = base._require_replace(
        body,
        "        ranges_ = std::move(kept); ++stats_.retired_ranges;",
        "        range_hint_.store(SIZE_MAX, std::memory_order_relaxed);\n        ranges_ = std::move(kept); ++stats_.retired_ranges;",
        "glimmer15_reader_reset_hint_on_unmap",
    )
    body = base._require_replace(
        body,
        "    std::array<Handle, 8> handles_{};",
        "    std::array<Handle, 128> handles_{};",
        "glimmer15_reader_expand_fd_handle_cache_128",
    )
    return "\n".join([
        "// SPDX-License-Identifier: MIT",
        "#pragma once",
        "#include <atomic>",
        '#include "mapped_source.h"',
        '#include "immutable_row_cache.h"',
        "#define QWEN_IMMUTABLE_ROW_CACHE 1",
        "namespace qwen_app {",
        "inline std::atomic<unsigned> Q2_reader_candidate_mode{1};",
        body,
        "} // namespace qwen_app",
        "",
    ])


def validate_glimmer15_repo_isolation_contracts() -> tuple[dict, dict, dict]:
    """Verify committed PS5-MuseGlimmer-1.5 config and dependency lock isolation before building."""
    app_cfg = json.loads((ROOT / "config/app.json").read_text(encoding="utf-8"))
    geom_cfg = json.loads((ROOT / "config/glimmer15_geometry.json").read_text(encoding="utf-8"))
    lock_cfg = json.loads((ROOT / "native/glimmer15/dependencies.lock.json").read_text(encoding="utf-8"))
    dev_cfg = json.loads((ROOT / "config/development.json").read_text(encoding="utf-8"))

    if app_cfg.get("title_id") != base.GLIMMER15_TITLE_ID or app_cfg.get("title_id") in ("PPSA99191", "PPSA99194"):
        raise ValueError(f"Expected isolated Title ID {base.GLIMMER15_TITLE_ID}, got {app_cfg.get('title_id')}")
    if app_cfg.get("port") != base.GLIMMER15_DEFAULT_PORT or app_cfg.get("port") in (8086, 8087):
        raise ValueError(f"Expected isolated port {base.GLIMMER15_DEFAULT_PORT}, got {app_cfg.get('port')}")
    if app_cfg.get("model_id") != base.GLIMMER15_MODEL_ID:
        raise ValueError(f"Expected model_id {base.GLIMMER15_MODEL_ID}, got {app_cfg.get('model_id')}")

    layout = geom_cfg.get("ps5_memory_and_cache_targets", {})
    if layout.get("embd_shard_magic") != "MGEMQ801" or layout.get("ssd_prefix_magic") != "MGPXSSD1":
        raise ValueError("Muse Glimmer 1.5 cache magic headers must remain isolated (MGEMQ801 / MGPXSSD1)")

    for flag in (
        "console_operations_enabled",
        "deployment_enabled",
        "console_validation_enabled",
        "validation_deployment_enabled",
    ):
        if dev_cfg.get(flag) is not False:
            raise ValueError(f"Committed config/development.json flag {flag} must remain False")

    return app_cfg, geom_cfg, lock_cfg


def _patch_muse_glimmer_final_layer_crop(muse_src_text: str) -> str:
    """Apply PS5 Muse Glimmer 1.5 graph optimizations:
    1) Final-layer (il == n_layer - 1) pre-wqkv_gate/wo inp_out_ids logit cropping
    2) Consecutive Q-norm+RoPE then K-norm+RoPE ordering so ggml-vulkan triggers RMS_NORM_MUL_ROPE fusion
    3) Monotonic post-lm_head scale/tanh softcap elision + GPU Top-2 Argmax+Margin (qwen_argmax_m) reduction
    """
    if "attn_inp = ggml_get_rows(ctx0, attn_inp, inp_out_ids);" in muse_src_text:
        return muse_src_text
    out = base._require_replace(
        muse_src_text,
        '#include "models.h"\n',
        '#include "models.h"\n'
        '#include <cstring>\n'
        'extern "C" bool qwen_app_route_is_decode();\n'
        'extern "C" bool glimmer15_decode_needs_full_logits() noexcept;\n'
        'extern "C" bool glimmer15_decode_needs_q4sk_logits() noexcept;\n',
        "glimmer15_muse_extern_decls",
    )
    out = base._require_replace(
        out,
        "        case 52: type = LLM_TYPE_30B; break;",
        "        case 4 ... 48:\n"
        "        case 52: type = LLM_TYPE_30B; break;",
        "glimmer15_muse_dual_ps5_layer_counts",
    )
    out = base._require_replace(
        out,
        '    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);\n'
        '    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);',
        "    const int head_opt_flags = (n_layer < 52) ? llama_model_loader::TENSOR_NOT_REQUIRED : 0;\n"
        '    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, head_opt_flags);\n'
        '    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, head_opt_flags);',
        "glimmer15_muse_head_optional_output_tensors",
    )
    out = base._require_replace(
        out,
        "    inpL = build_inp_embd(model.tok_embd);\n"
        "    inpL = build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS, -1);\n"
        '    cb(inpL, "embd_norm", -1);',
        "    inpL = build_inp_embd(model.tok_embd);\n"
        "    if (!ubatch.embd) {\n"
        "        inpL = build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS, -1);\n"
        '        cb(inpL, "embd_norm", -1);\n'
        "    }",
        "glimmer15_muse_tail_skip_embd_norm_on_raw_embd",
    )
    out = base._require_replace(
        out,
        "    ggml_tensor * inp_out_ids = build_inp_out_ids();",
        "    ggml_tensor * inp_out_ids = model.output ? build_inp_out_ids() : nullptr;",
        "glimmer15_muse_head_skip_unused_inp_out_ids",
    )
    out = base._require_replace(
        out,
        "    for (int il = 0; il < n_layer; ++il) {\n",
        "    ggml_tensor * prenormed_cur = nullptr;\n\n"
        "    for (int il = 0; il < n_layer; ++il) {\n",
        "glimmer15_prenormed_cur_decl",
    )
    out = base._require_replace(
        out,
        "        // pre-attention norm (weight+1 folded at conversion time)\n"
        "        cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);\n"
        '        cb(cur, "attn_norm", il);\n',
        "        // pre-attention norm (weight+1 folded at conversion time; elided when fused into prior pnpf)\n"
        "        if (prenormed_cur) {\n"
        "            cur = prenormed_cur;\n"
        "            prenormed_cur = nullptr;\n"
        "        } else {\n"
        "            cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);\n"
        "        }\n"
        '        cb(cur, "attn_norm", il);\n',
        "glimmer15_elide_fused_attn_norm",
    )
    old_qk_norm_rope = (
        "            Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, NULL, LLM_NORM_RMS, il);\n"
        "            Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, NULL, LLM_NORM_RMS, il);\n"
        '            cb(Qcur, "Qcur_normed", il);\n'
        '            cb(Kcur, "Kcur_normed", il);\n\n'
        "            if (use_rope) {\n"
        "                Qcur = ggml_rope_ext(\n"
        "                        ctx0, Qcur, inp_pos, nullptr,\n"
        "                        n_rot, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,\n"
        "                        ext_factor, attn_factor, beta_fast, beta_slow);\n"
        '                cb(Qcur, "Qcur_rope", il);\n\n'
        "                Kcur = ggml_rope_ext(\n"
        "                        ctx0, Kcur, inp_pos, nullptr,\n"
        "                        n_rot, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,\n"
        "                        ext_factor, attn_factor, beta_fast, beta_slow);\n"
        '                cb(Kcur, "Kcur_rope", il);\n'
        "            }"
    )
    new_qk_norm_rope = (
        "            const bool can_fuse_qknr =\n"
        "                Qcur && Kcur && inp_pos &&\n"
        "                model.layers[il].attn_q_norm && model.layers[il].attn_k_norm &&\n"
        "                Qcur->type == GGML_TYPE_F32 && Kcur->type == GGML_TYPE_F32 &&\n"
        "                model.layers[il].attn_q_norm->type == GGML_TYPE_F32 &&\n"
        "                model.layers[il].attn_k_norm->type == GGML_TYPE_F32 &&\n"
        "                inp_pos->type == GGML_TYPE_I32 && inp_pos->nb[0] == sizeof(int32_t) &&\n"
        "                Qcur->ne[0] == 128 && Qcur->ne[1] == 32 && Qcur->ne[3] == 1 &&\n"
        "                Kcur->ne[0] == 128 && Kcur->ne[1] == 2 && Kcur->ne[2] == Qcur->ne[2] && Kcur->ne[3] == 1 &&\n"
        "                Qcur->nb[0] == sizeof(float) && Kcur->nb[0] == sizeof(float) &&\n"
        "                ((Qcur->nb[1] | Qcur->nb[2] | Kcur->nb[1] | Kcur->nb[2]) & 7u) == 0u &&\n"
        "                (!use_rope || (rope_type == LLAMA_ROPE_TYPE_NORM && ext_factor == 0.0f && (n_rot & 1) == 0));\n"
        "            if (can_fuse_qknr) {\n"
        "                const int64_t n_tok_qk = Qcur->ne[2];\n"
        "                ggml_tensor * qknr = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 4352, n_tok_qk);\n"
        "                qknr->op = GGML_OP_UPSCALE;\n"
        "                qknr->op_params[0] = 0;\n"
        "                qknr->op_params[1] = use_rope ? 1 : 0;\n"
        "                qknr->op_params[2] = static_cast<int32_t>(n_rot / 2);\n"
        "                const float qk_eps = hparams.f_norm_rms_eps;\n"
        "                const float theta_scale = use_rope ? powf(freq_base_l, -2.0f / float(n_rot)) : 1.0f;\n"
        "                std::memcpy(&qknr->op_params[3], &qk_eps, sizeof(float));\n"
        "                std::memcpy(&qknr->op_params[4], &theta_scale, sizeof(float));\n"
        "                std::memcpy(&qknr->op_params[5], &freq_scale_l, sizeof(float));\n"
        "                std::memcpy(&qknr->op_params[6], &attn_factor, sizeof(float));\n"
        "                qknr->src[0] = Qcur;\n"
        "                qknr->src[1] = Kcur;\n"
        "                qknr->src[2] = model.layers[il].attn_q_norm;\n"
        "                qknr->src[3] = model.layers[il].attn_k_norm;\n"
        "                qknr->src[4] = inp_pos;\n"
        '                ggml_format_name(qknr, "qwen_glim_qknr_%d", il);\n'
        "                Qcur = ggml_view_3d(ctx0, qknr, 128, 32, n_tok_qk,\n"
        "                        128 * sizeof(float), 4096 * sizeof(float), 0);\n"
        "                Kcur = ggml_view_3d(ctx0, qknr, 128, 2, n_tok_qk,\n"
        "                        128 * sizeof(float), 256 * sizeof(float), static_cast<size_t>(n_tok_qk) * 4096 * sizeof(float));\n"
        '                cb(Qcur, "Qcur_rope", il);\n'
        '                cb(Kcur, "Kcur_rope", il);\n'
        "            } else {\n"
        "                Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, NULL, LLM_NORM_RMS, il);\n"
        '                cb(Qcur, "Qcur_normed", il);\n'
        "                if (use_rope) {\n"
        "                    Qcur = ggml_rope_ext(\n"
        "                            ctx0, Qcur, inp_pos, nullptr,\n"
        "                            n_rot, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,\n"
        "                            ext_factor, attn_factor, beta_fast, beta_slow);\n"
        '                    cb(Qcur, "Qcur_rope", il);\n'
        "                }\n\n"
        "                Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, NULL, LLM_NORM_RMS, il);\n"
        '                cb(Kcur, "Kcur_normed", il);\n'
        "                if (use_rope) {\n"
        "                    Kcur = ggml_rope_ext(\n"
        "                            ctx0, Kcur, inp_pos, nullptr,\n"
        "                            n_rot, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,\n"
        "                            ext_factor, attn_factor, beta_fast, beta_slow);\n"
        '                    cb(Kcur, "Kcur_rope", il);\n'
        "                }\n"
        "            }"
    )
    out = base._require_replace(out, old_qk_norm_rope, new_qk_norm_rope, "glimmer15_fuse_qk_norm_rope_order")

    old_qkv_and_gate = (
        "            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,\n"
        "                    n_embd_head, n_head, n_head_kv, il);\n\n"
        "            // gate = wqkv_gate @ attn_inp (from pre-attn hidden state)\n"
        "            ggml_tensor * gate = build_lora_mm(model.layers[il].wqkv_gate, attn_inp);\n"
        '            cb(gate, "attn_gate_proj", il);\n\n'
    )
    new_qkv_and_gate = (
        "            ggml_tensor * Qcur = nullptr;\n"
        "            ggml_tensor * Kcur = nullptr;\n"
        "            ggml_tensor * Vcur = nullptr;\n"
        "            ggml_tensor * gate = nullptr;\n"
        "            const bool can_fuse_qkvg =\n"
        "                loras->empty() &&\n"
        "                (il < n_layer - 1 || !model.output || !inp_out_ids || cur->ne[1] == n_outputs) &&\n"
        "                cur->type == GGML_TYPE_F32 && ggml_is_contiguous(cur) &&\n"
        "                cur->ne[0] == 6656 && cur->ne[1] >= 1 && (cur->ne[1] <= 16 || (model.layers[il].wq && model.layers[il].wq->type == GGML_TYPE_IQ4_XS && cur->ne[1] <= 1024)) && cur->ne[2] == 1 && cur->ne[3] == 1 &&\n"
        "                !model.layers[il].wqkv &&\n"
        "                model.layers[il].wq && model.layers[il].wk && model.layers[il].wv && model.layers[il].wqkv_gate &&\n"
        "                !model.layers[il].wq_b && !model.layers[il].wk_b && !model.layers[il].wv_b &&\n"
        "                !model.layers[il].wq_s && !model.layers[il].wk_s && !model.layers[il].wv_s &&\n"
        "                (model.layers[il].wq->type == GGML_TYPE_IQ3_XXS || model.layers[il].wq->type == GGML_TYPE_IQ4_XS) &&\n"
        "                model.layers[il].wk->type == model.layers[il].wq->type &&\n"
        "                model.layers[il].wv->type == model.layers[il].wq->type &&\n"
        "                model.layers[il].wqkv_gate->type == model.layers[il].wq->type &&\n"
        "                model.layers[il].wq->ne[0] == 6656 && model.layers[il].wq->ne[1] == 4096 &&\n"
        "                model.layers[il].wk->ne[0] == 6656 && model.layers[il].wk->ne[1] == 256 &&\n"
        "                model.layers[il].wv->ne[0] == 6656 && model.layers[il].wv->ne[1] == 256 &&\n"
        "                model.layers[il].wqkv_gate->ne[0] == 6656 && model.layers[il].wqkv_gate->ne[1] == 4096;\n"
        "            if (can_fuse_qkvg) {\n"
        "                const int64_t n_tok_qkvg = cur->ne[1];\n"
        "                ggml_tensor * qkvg = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 8704, n_tok_qkvg);\n"
        "                qkvg->op = GGML_OP_UPSCALE;\n"
        "                qkvg->op_params[0] = 0;\n"
        "                qkvg->src[0] = cur;\n"
        "                qkvg->src[1] = model.layers[il].wq;\n"
        "                qkvg->src[2] = model.layers[il].wk;\n"
        "                qkvg->src[3] = model.layers[il].wv;\n"
        "                qkvg->src[4] = model.layers[il].wqkv_gate;\n"
        '                ggml_format_name(qkvg, "qwen_glim_qkvg_%d", il);\n'
        "                Qcur = ggml_view_3d(ctx0, qkvg, n_embd_head, n_head, n_tok_qkvg,\n"
        "                        n_embd_head * sizeof(float), 4096 * sizeof(float), 0);\n"
        "                Kcur = ggml_view_3d(ctx0, qkvg, n_embd_head, n_head_kv, n_tok_qkvg,\n"
        "                        n_embd_head * sizeof(float), 256 * sizeof(float), 4096 * n_tok_qkvg * sizeof(float));\n"
        "                Vcur = ggml_view_3d(ctx0, qkvg, n_embd_head, n_head_kv, n_tok_qkvg,\n"
        "                        n_embd_head * sizeof(float), 256 * sizeof(float), 4352 * n_tok_qkvg * sizeof(float));\n"
        "                gate = ggml_view_2d(ctx0, qkvg, 4096, n_tok_qkvg,\n"
        "                        4096 * sizeof(float), 4608 * n_tok_qkvg * sizeof(float));\n"
        "            } else {\n"
        "                auto [q_sep, k_sep, v_sep] = build_qkv(model.layers[il], cur,\n"
        "                        n_embd_head, n_head, n_head_kv, il);\n"
        "                Qcur = q_sep;\n"
        "                Kcur = k_sep;\n"
        "                Vcur = v_sep;\n"
        "            }\n\n"
    )
    out = base._require_replace(out, old_qkv_and_gate, new_qkv_and_gate, "glimmer15_fused_qkvg_dispatch")

    old_after_attn = (
        '            cb(cur, "attn_out", il);\n\n'
        "            gate = ggml_sigmoid(ctx0, gate);\n"
        '            cb(gate, "attn_gate_sig", il);\n'
        "            cur = ggml_mul(ctx0, cur, gate);\n"
        '            cb(cur, "attn_gated", il);\n\n'
        "            cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);\n"
        '            cb(cur, "attn_o_proj", il);'
    )
    new_after_attn = (
        '            cb(cur, "attn_out", il);\n\n'
        "            if (model.output != nullptr && il == n_layer - 1 && inp_out_ids) {\n"
        "                cur   = ggml_get_rows(ctx0, cur,   inp_out_ids);\n"
        "                inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);\n"
        "                if (gate) {\n"
        "                    gate = ggml_get_rows(ctx0, gate, inp_out_ids);\n"
        "                } else {\n"
        "                    attn_inp = ggml_get_rows(ctx0, attn_inp, inp_out_ids);\n"
        "                }\n"
        "            }\n\n"
        "            if (!gate) {\n"
        "                gate = build_lora_mm(model.layers[il].wqkv_gate, attn_inp);\n"
        '                cb(gate, "attn_gate_proj", il);\n'
        "            }\n\n"
        "            const bool can_fuse_wog =\n"
        "                loras->empty() && !model.layers[il].wo_s && model.layers[il].wo &&\n"
        "                (model.layers[il].wo->type == GGML_TYPE_IQ2_XS ||\n"
        "                 model.layers[il].wo->type == GGML_TYPE_IQ3_XXS ||\n"
        "                 model.layers[il].wo->type == GGML_TYPE_IQ4_XS) &&\n"
        "                model.layers[il].wo->ne[0] == 4096 && model.layers[il].wo->ne[1] == 6656 &&\n"
        "                cur->type == GGML_TYPE_F32 && gate->type == GGML_TYPE_F32 &&\n"
        "                ggml_is_contiguous(cur) && ggml_is_contiguous(gate) &&\n"
        "                cur->ne[0] == 4096 && cur->ne[1] >= 1 && (cur->ne[1] <= 16 || (model.layers[il].wo->type == GGML_TYPE_IQ4_XS && cur->ne[1] <= 1024)) && cur->ne[2] == 1 && cur->ne[3] == 1 &&\n"
        "                gate->ne[0] == 4096 && gate->ne[1] == cur->ne[1] && gate->ne[2] == 1 && gate->ne[3] == 1;\n"
        "            if (can_fuse_wog) {\n"
        "                ggml_tensor * wog = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 6656, cur->ne[1]);\n"
        "                wog->op = GGML_OP_UPSCALE;\n"
        "                wog->op_params[0] = 0;\n"
        "                wog->src[0] = cur;\n"
        "                wog->src[1] = model.layers[il].wo;\n"
        "                wog->src[2] = gate;\n"
        '                ggml_format_name(wog, "qwen_glim_wog_%d", il);\n'
        "                cur = wog;\n"
        "            } else {\n"
        "                gate = ggml_sigmoid(ctx0, gate);\n"
        '                cb(gate, "attn_gate_sig", il);\n'
        "                cur = ggml_mul(ctx0, cur, gate);\n"
        '                cb(cur, "attn_gated", il);\n\n'
        "                cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);\n"
        '                cb(cur, "attn_o_proj", il);\n'
        "            }"
    )
    out = base._require_replace(out, old_after_attn, new_after_attn, "glimmer15_insert_cropped_gate")

    old_late_crop = (
        "        if (il == n_layer - 1 && inp_out_ids) {\n"
        "            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);\n"
        "            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);\n"
        "        }\n\n"
    )
    out = base._require_replace(out, old_late_crop, "", "glimmer15_remove_post_wo_crop")

    old_ffn_block = (
        "        cur = ggml_rms_norm(ctx0, cur, post_norm_eps);\n"
        "        cur = ggml_mul(ctx0, cur, model.layers[il].attn_post_norm);\n"
        '        cb(cur, "attn_post_norm", il);\n\n'
        "        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);\n"
        '        cb(ffn_inp, "ffn_inp", il);\n\n'
        "        // pre-FFN norm\n"
        "        cur = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);\n"
        '        cb(cur, "ffn_norm", il);\n\n'
        "        // SwiGLU dense FFN\n"
        "        cur = build_ffn(cur,\n"
        "                model.layers[il].ffn_up,   NULL, NULL,\n"
        "                model.layers[il].ffn_gate, NULL, NULL,\n"
        "                model.layers[il].ffn_down, NULL, NULL,\n"
        "                NULL,\n"
        "                LLM_FFN_SILU, LLM_FFN_PAR, il);\n"
        '        cb(cur, "ffn_out", il);\n\n'
        "        cur = ggml_rms_norm(ctx0, cur, post_norm_eps);\n"
        "        cur = ggml_mul(ctx0, cur, model.layers[il].ffn_post_norm);\n"
        '        cb(cur, "ffn_post_norm", il);\n\n'
        "        cur = ggml_add(ctx0, cur, ffn_inp);\n"
        "        cur = build_cvec(cur, il);\n"
        '        cb(cur, "l_out", il);\n\n'
        "        inpL = cur;\n"
        "    }\n\n"
        "    cur = inpL;\n\n"
        "    // final norm\n"
        "    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);"
    )
    new_ffn_block = (
        "        ggml_tensor * ffn_inp = nullptr;\n"
        "        ggml_tensor * pnpa_node = nullptr;\n"
        "        if (cur->type == GGML_TYPE_F32 && inpSA->type == GGML_TYPE_F32 &&\n"
        "            model.layers[il].attn_post_norm && model.layers[il].ffn_norm &&\n"
        "            model.layers[il].attn_post_norm->type == GGML_TYPE_F32 &&\n"
        "            model.layers[il].ffn_norm->type == GGML_TYPE_F32 &&\n"
        "            ggml_is_contiguous(cur) && ggml_is_contiguous(inpSA) &&\n"
        "            cur->ne[0] == 6656 && cur->ne[2] == 1 && cur->ne[3] == 1 &&\n"
        "            inpSA->ne[0] == 6656 && inpSA->ne[1] == cur->ne[1] && inpSA->ne[2] == 1 && inpSA->ne[3] == 1) {\n"
        "            const int64_t n_tok_pnpa = cur->ne[1];\n"
        "            ggml_tensor * pnpa = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 6656, 2 * n_tok_pnpa);\n"
        "            pnpa->op = GGML_OP_UPSCALE;\n"
        "            pnpa->op_params[0] = 0;\n"
        "            const float pre_eps = hparams.f_norm_rms_eps;\n"
        "            std::memcpy(&pnpa->op_params[1], &post_norm_eps, sizeof(float));\n"
        "            std::memcpy(&pnpa->op_params[2], &pre_eps, sizeof(float));\n"
        "            pnpa->src[0] = cur;\n"
        "            pnpa->src[1] = model.layers[il].attn_post_norm;\n"
        "            pnpa->src[2] = inpSA;\n"
        "            pnpa->src[3] = model.layers[il].ffn_norm;\n"
        '            ggml_format_name(pnpa, "qwen_glim_pnpa_%d", il);\n'
        "            pnpa->op_params[3] = 0;\n"
        "            pnpa_node = pnpa;\n"
        "            ffn_inp = ggml_view_2d(ctx0, pnpa, 6656, n_tok_pnpa, 6656 * sizeof(float), 0);\n"
        "            cur     = ggml_view_2d(ctx0, pnpa, 6656, n_tok_pnpa, 6656 * sizeof(float), static_cast<size_t>(n_tok_pnpa) * 6656 * sizeof(float));\n"
        '            cb(ffn_inp, "ffn_inp", il);\n'
        '            cb(cur, "ffn_norm", il);\n'
        "        } else {\n"
        "            cur = ggml_rms_norm(ctx0, cur, post_norm_eps);\n"
        "            cur = ggml_mul(ctx0, cur, model.layers[il].attn_post_norm);\n"
        '            cb(cur, "attn_post_norm", il);\n'
        "            ffn_inp = ggml_add(ctx0, cur, inpSA);\n"
        '            cb(ffn_inp, "ffn_inp", il);\n'
        "            cur = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);\n"
        '            cb(cur, "ffn_norm", il);\n'
        "        }\n\n"
        "        // SwiGLU dense FFN (PS5 4-Wave64 SOA4 fused ffn_gate + ffn_up + SwiGLU for N=1..16; 64x32/128x128 2D GEMM for N>=17)\n"
        "        if (loras->empty() &&\n"
        "            cur->type == GGML_TYPE_F32 && ggml_is_contiguous(cur) &&\n"
        "            cur->ne[0] == 6656 && cur->ne[1] >= 1 && (cur->ne[1] <= 16 || (model.layers[il].ffn_gate && model.layers[il].ffn_gate->type == GGML_TYPE_IQ4_XS && cur->ne[1] >= 17 && cur->ne[1] <= 1024)) && cur->ne[2] == 1 && cur->ne[3] == 1 &&\n"
        "            model.layers[il].ffn_gate && model.layers[il].ffn_up && model.layers[il].ffn_down &&\n"
        "            (model.layers[il].ffn_gate->type == GGML_TYPE_IQ2_XS ||\n"
        "             model.layers[il].ffn_gate->type == GGML_TYPE_IQ2_S  ||\n"
        "             model.layers[il].ffn_gate->type == GGML_TYPE_IQ4_XS) &&\n"
        "            model.layers[il].ffn_up->type == model.layers[il].ffn_gate->type &&\n"
        "            model.layers[il].ffn_gate->ne[0] == 6656 && model.layers[il].ffn_gate->ne[1] == 19968 &&\n"
        "            model.layers[il].ffn_up->ne[0] == 6656 && model.layers[il].ffn_up->ne[1] == 19968) {\n"
        "            ggml_tensor * gu = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 19968, cur->ne[1]);\n"
        "            gu->op = GGML_OP_UPSCALE;\n"
        "            gu->op_params[0] = 0;\n"
        "            gu->src[0] = cur;\n"
        "            gu->src[1] = model.layers[il].ffn_gate;\n"
        "            gu->src[2] = model.layers[il].ffn_up;\n"
        "            if (cur->ne[1] > 64 && cur->ne[1] <= 1024 && model.layers[il].ffn_gate->type == GGML_TYPE_IQ4_XS) {\n"
        "                if (pnpa_node) pnpa_node->op_params[3] = 1;\n"
        "                if (model.layers[il].ffn_down && model.layers[il].ffn_down->type == GGML_TYPE_IQ4_XS &&\n"
        "                    ggml_is_contiguous(model.layers[il].ffn_down) &&\n"
        "                    model.layers[il].ffn_down->ne[0] == 19968 && model.layers[il].ffn_down->ne[1] == 6656) {\n"
        "                    gu->src[3] = model.layers[il].ffn_down;\n"
        "                }\n"
        "            }\n"
        '            ggml_format_name(gu, "qwen_glim_fgu_%d", il);\n'
        "            cur = build_lora_mm(model.layers[il].ffn_down, gu);\n"
        "        } else {\n"
        "            cur = build_ffn(cur,\n"
        "                    model.layers[il].ffn_up,   NULL, NULL,\n"
        "                    model.layers[il].ffn_gate, NULL, NULL,\n"
        "                    model.layers[il].ffn_down, NULL, NULL,\n"
        "                    NULL,\n"
        "                    LLM_FFN_SILU, LLM_FFN_PAR, il);\n"
        "        }\n"
        '        cb(cur, "ffn_out", il);\n\n'
        "        ggml_tensor * next_norm_w = (il + 1 < n_layer)\n"
        "            ? model.layers[il + 1].attn_norm\n"
        "            : (model.output_norm ? model.output_norm : model.layers[0].attn_norm);\n"
        "        if ((!cvec || cvec->tensor_for(il) == nullptr) &&\n"
        "            cur->type == GGML_TYPE_F32 && ffn_inp->type == GGML_TYPE_F32 &&\n"
        "            model.layers[il].ffn_post_norm && next_norm_w &&\n"
        "            model.layers[il].ffn_post_norm->type == GGML_TYPE_F32 &&\n"
        "            next_norm_w->type == GGML_TYPE_F32 &&\n"
        "            ggml_is_contiguous(cur) && ggml_is_contiguous(ffn_inp) &&\n"
        "            cur->ne[0] == 6656 && cur->ne[2] == 1 && cur->ne[3] == 1 &&\n"
        "            ffn_inp->ne[0] == 6656 && ffn_inp->ne[1] == cur->ne[1] && ffn_inp->ne[2] == 1 && ffn_inp->ne[3] == 1) {\n"
        "            const int64_t n_tok_pnpf = cur->ne[1];\n"
        "            ggml_tensor * pnpf = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 6656, 2 * n_tok_pnpf);\n"
        "            pnpf->op = GGML_OP_UPSCALE;\n"
        "            pnpf->op_params[0] = 0;\n"
        "            const float pre_eps = hparams.f_norm_rms_eps;\n"
        "            std::memcpy(&pnpf->op_params[1], &post_norm_eps, sizeof(float));\n"
        "            std::memcpy(&pnpf->op_params[2], &pre_eps, sizeof(float));\n"
        "            pnpf->src[0] = cur;\n"
        "            pnpf->src[1] = model.layers[il].ffn_post_norm;\n"
        "            pnpf->src[2] = ffn_inp;\n"
        "            pnpf->src[3] = next_norm_w;\n"
        '            ggml_format_name(pnpf, "qwen_glim_pnpf_%d", il);\n'
        "            const bool next_qkvg_fp16 =\n"
        "                loras->empty() &&\n"
        "                (il + 1 < n_layer) &&\n"
        "                (il + 1 < n_layer - 1 || !model.output || !inp_out_ids || n_tok_pnpf == n_outputs) &&\n"
        "                (n_tok_pnpf > 64 && n_tok_pnpf <= 1024) &&\n"
        "                !model.layers[il + 1].wqkv &&\n"
        "                model.layers[il + 1].wq && model.layers[il + 1].wk && model.layers[il + 1].wv && model.layers[il + 1].wqkv_gate &&\n"
        "                !model.layers[il + 1].wq_b && !model.layers[il + 1].wk_b && !model.layers[il + 1].wv_b &&\n"
        "                !model.layers[il + 1].wq_s && !model.layers[il + 1].wk_s && !model.layers[il + 1].wv_s &&\n"
        "                model.layers[il + 1].wq->type == GGML_TYPE_IQ4_XS &&\n"
        "                model.layers[il + 1].wk->type == GGML_TYPE_IQ4_XS &&\n"
        "                model.layers[il + 1].wv->type == GGML_TYPE_IQ4_XS &&\n"
        "                model.layers[il + 1].wqkv_gate->type == GGML_TYPE_IQ4_XS &&\n"
        "                model.layers[il + 1].wq->ne[0] == 6656 && model.layers[il + 1].wq->ne[1] == 4096 &&\n"
        "                model.layers[il + 1].wk->ne[0] == 6656 && model.layers[il + 1].wk->ne[1] == 256 &&\n"
        "                model.layers[il + 1].wv->ne[0] == 6656 && model.layers[il + 1].wv->ne[1] == 256 &&\n"
        "                model.layers[il + 1].wqkv_gate->ne[0] == 6656 && model.layers[il + 1].wqkv_gate->ne[1] == 4096;\n"
        "            pnpf->op_params[3] = next_qkvg_fp16 ? 1 : 0;\n"
        "            cur           = ggml_view_2d(ctx0, pnpf, 6656, n_tok_pnpf, 6656 * sizeof(float), 0);\n"
        "            prenormed_cur = ggml_view_2d(ctx0, pnpf, 6656, n_tok_pnpf, 6656 * sizeof(float), static_cast<size_t>(n_tok_pnpf) * 6656 * sizeof(float));\n"
        '            cb(cur, "l_out", il);\n'
        "            inpL = cur;\n"
        "        } else {\n"
        "            cur = ggml_rms_norm(ctx0, cur, post_norm_eps);\n"
        "            cur = ggml_mul(ctx0, cur, model.layers[il].ffn_post_norm);\n"
        '            cb(cur, "ffn_post_norm", il);\n'
        "            cur = ggml_add(ctx0, cur, ffn_inp);\n"
        "            cur = build_cvec(cur, il);\n"
        '            cb(cur, "l_out", il);\n'
        "            inpL = cur;\n"
        "            prenormed_cur = nullptr;\n"
        "        }\n"
        "    }\n\n"
        "    if (!model.output) {\n"
        "        res->t_embd = inpL;\n"
        "        res->t_logits = nullptr;\n"
        "        ggml_build_forward_expand(gf, inpL);\n"
        "        return;\n"
        "    }\n\n"
        "    cur = inpL;\n\n"
        "    // final norm (already computed in pnpf_{n_layer-1} Slab 1 when fused)\n"
        "    if (prenormed_cur) {\n"
        "        cur = prenormed_cur;\n"
        "        prenormed_cur = nullptr;\n"
        "    } else {\n"
        "        cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);\n"
        "    }"
    )
    out = base._require_replace(out, old_ffn_block, new_ffn_block, "glimmer15_fused_ffn_gu_dispatch")

    old_lm_head_tail = (
        "    // lm_head, followed by output multiplier\n"
        "    cur = build_lora_mm(model.output, cur, model.output_s);\n"
        "    cur = ggml_scale(ctx0, cur, hparams.f_logit_scale);\n\n"
        "    // Final logit tanh softcap (from gemma3.cpp).\n"
        "    if (hparams.f_final_logit_softcapping) {\n"
        "        cur = ggml_scale(ctx0, cur, 1.0f / hparams.f_final_logit_softcapping);\n"
        "        cur = ggml_tanh(ctx0, cur);\n"
        "        cur = ggml_scale(ctx0, cur, hparams.f_final_logit_softcapping);\n"
        "    }\n\n"
        '    cb(cur, "result_output", -1);\n'
        "    res->t_logits = cur;"
    )
    new_lm_head_tail = (
        "    // lm_head: f(x) = softcap * tanh((logit_scale / softcap) * x) with logit_scale > 0, softcap > 0\n"
        "    // is strictly monotonically increasing, so greedy / GBNF-greedy argmax is invariant under softcap elision.\n"
        "    cur = build_lora_mm(model.output, cur, model.output_s);\n"
        "    if (hparams.f_logit_scale <= 0.0f) {\n"
        "        cur = ggml_scale(ctx0, cur, hparams.f_logit_scale);\n"
        "    }\n"
        '    cb(cur, "result_output", -1);\n'
        "    if (!glimmer15_decode_needs_full_logits() && glimmer15_decode_needs_q4sk_logits() &&\n"
        "        n_outputs >= 1 && n_outputs <= 16 &&\n"
        "        cur->type == GGML_TYPE_F32 && ggml_is_contiguous(cur) && cur->ne[0] >= 1572 && cur->ne[1] == n_outputs) {\n"
        "        ggml_tensor * sk = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1572, n_outputs);\n"
        "        sk->op = GGML_OP_UPSCALE;\n"
        "        sk->op_params[0] = 0;\n"
        "        sk->src[0] = cur;\n"
        '        ggml_set_name(sk, "qwen_q4sk_m");\n'
        "        cur = sk;\n"
        "    } else if (qwen_app_route_is_decode() && !glimmer15_decode_needs_full_logits() &&\n"
        "        n_tokens <= 16 && n_outputs >= 1 && n_outputs <= 16 &&\n"
        "        cur->type == GGML_TYPE_F32 && ggml_is_contiguous(cur) && cur->ne[0] >= 1028 && cur->ne[1] == n_outputs) {\n"
        "        ggml_tensor * am = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1028, n_outputs);\n"
        "        am->op = GGML_OP_UPSCALE;\n"
        "        am->op_params[0] = 0;\n"
        "        am->src[0] = cur;\n"
        '        ggml_set_name(am, "qwen_argmax_m");\n'
        "        cur = am;\n"
        "    }\n"
        "    res->t_logits = cur;"
    )
    out = base._require_replace(out, old_lm_head_tail, new_lm_head_tail, "glimmer15_elide_softcap_and_gpu_argmax")
    return out


def build_glimmer15_selfs(
    *,
    provenance_dir: Path,
    workspace_dir: Path,
    llama_src_dir: Path,
    out_dir: Path,
    profiles: list[str],
    app_include_dir: Path | None = None,
    cache_provenance_dir: Path | None = None,
    graph_provenance_dir: Path | None = None,
    driver_root: Path | None = None,
    driver_manifest: Path | None = None,
    driver_archive: Path | None = None,
    owner_object: Path | None = None,
    identities_object: Path | None = None,
    arm_override: str | None = None,
) -> list[dict]:
    """Compile, link, audit 673 driver tables, and sign PS5-MuseGlimmer-1.5 eboot.bin SELFs on the host."""
    if not profiles:
        raise ValueError("At least one Muse Glimmer 1.5 profile must be requested")
    for p in profiles:
        if p not in base.GLIMMER15_PROFILES:
            raise ValueError(f"Unknown Muse Glimmer 1.5 profile: {p}")
    if arm_override and len(profiles) != 1:
        raise ValueError("--arm override requires a single --profile target")

    app_cfg, geom_cfg, lock_cfg = validate_glimmer15_repo_isolation_contracts()
    locked_profile_cache_id = (
        lock_cfg.get("ps5_vulkan_inference", {}).get("profile_cache_id") or base.GLIMMER15_DEFAULT_PROFILE_CACHE_ID
    )
    if locked_profile_cache_id in (base.DEFAULT_PROFILE_CACHE_ID, base.QWEN4_DEFAULT_PROFILE_CACHE_ID):
        raise ValueError("PS5-MuseGlimmer-1.5 profile_cache_id must remain isolated from Qwen3.8 and Qwen4")

    prov = provenance_dir.resolve()
    workspace = workspace_dir.resolve()
    llama_src = llama_src_dir.resolve()
    out_dir = out_dir.resolve()
    if ROOT in out_dir.parents or out_dir == ROOT:
        raise ValueError("Build output directory must reside outside the Git repository")
    app_inc = (app_include_dir or (ROOT / "native/app")).resolve()
    glimmer_inc = (ROOT / "native/glimmer15").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    msys_bin = workspace / "toolchain/msys-clang64/clang64/bin"
    shaderc_bin = workspace / "toolchain/shaderc-clang64/clang64/bin"
    llvm_bin = workspace / "toolchain/llvm-mingw-20261006-ucrt-x86_64/bin"
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join([str(msys_bin), str(shaderc_bin), str(llvm_bin), env.get("PATH", "")])

    seb = json.loads((prov / "selected-entry-build.private.json").read_text(encoding="utf-8"))
    reb = json.loads((prov / "current-native-rebuild.private.json").read_text(encoding="utf-8"))
    ret = json.loads((prov / "retained-relink-inputs.private.json").read_text(encoding="utf-8"))
    orig_link_rec = json.loads((prov / "native-link.receipt.private.json").read_text(encoding="utf-8"))

    remap: dict[str, str] = {}
    for item in ret:
        if isinstance(item, dict) and "original_path" in item and "path" in item:
            remap[item["original_path"]] = item["path"]
            remap[item["original_path"].replace("\\", "/")] = item["path"]

    api_overlay = out_dir / "api_headers"
    if api_overlay.exists():
        shutil.rmtree(api_overlay)
    api_overlay.mkdir(parents=True, exist_ok=True)
    for header_name in API_OVERLAY_HEADERS:
        shutil.copy2(app_inc / header_name, api_overlay / header_name)
    # Mirror native/glimmer15 headers so both "../glimmer15/*.h" and "glimmer15/*.h" resolve from api_overlay
    glimmer_overlay = out_dir / "glimmer15"
    if glimmer_overlay.exists():
        shutil.rmtree(glimmer_overlay)
    shutil.copytree(glimmer_inc, glimmer_overlay)
    shutil.copytree(glimmer_inc, api_overlay / "glimmer15")

    p1_dir = prov / "P1-entry-source-65235"
    vfs_src = p1_dir / "selected-view.private.json"
    vfs_out: Path | None = None
    if vfs_src.is_file():
        vfs_rewritten = base.rewrite_vfs_overlay(
            json.loads(vfs_src.read_text(encoding="utf-8")),
            app_inc,
            p1_dir,
        )
        # Ensure memory_admission.h in app_inc overrides any retained P1 view
        for root_item in vfs_rewritten.get("roots", []):
            if isinstance(root_item, dict) and str(root_item.get("name", "")).endswith("/memory_admission.h"):
                root_item["external-contents"] = (app_inc / "memory_admission.h").resolve().as_posix()
        vfs_out = out_dir / "selected-view.overlay.json"
        vfs_out.write_text(json.dumps(vfs_rewritten, indent=2) + "\n", encoding="utf-8")

    nm_exe = llvm_bin / "llvm-nm.exe"
    ar_exe = llvm_bin / "llvm-ar.exe"
    objcopy = llvm_bin / "llvm-objcopy.exe"
    sdk_root = workspace / "toolchain/ps5-sdk-radv/ps5-payload-sdk"
    sdk_inc = sdk_root / "target/include"

    app_cxx_base = [
        str(llvm_bin / "clang++.exe"),
        "--no-default-config",
        "--target=x86_64-sie-ps5",
        "-fno-stack-protector",
        "-fno-plt",
        "-femulated-tls",
        "-fdenormal-fp-math=ieee",
        "-fPIC",
        "-std=c++17",
        "-O1",
        "-DNDEBUG",
        "-fvisibility-nodllstorageclass=default",
        "-fexceptions",
        "-fcxx-exceptions",
        "-frtti",
        "-nostdinc++",
        "-isystem",
        str(sdk_inc / "c++/v1"),
        "-isystem",
        str(sdk_inc),
        "-DQWEN_NATIVE_PLATFORM=1",
        "-DGLIMMER15_NATIVE_TITLE=1",
        "-I",
        str(api_overlay),
        "-I",
        str(ROOT / "native"),
        "-I",
        str(app_inc),
        "-I",
        str(llama_src / "include"),
        "-I",
        str(llama_src / "ggml/include"),
        "-I",
        str(llama_src / "common"),
        "-I",
        str(llama_src / "vendor/hash"),
        "-I",
        str(llama_src / "src"),
        "-I",
        str(llama_src / "vendor"),
        "-I",
        str(llama_src / "vendor/nlohmann"),
        "-I",
        str(llama_src / "vendor/cpp-httplib"),
    ]

    # 0a. Glimmer 1.5 startup.o (accepts ps5-glimmer15-app-v1 + headless-openai-server + :8088 + /app0/glimmer15-runtime).
    startup_obj = out_dir / "glimmer15_api_startup.o"
    res_st = subprocess.run(
        [*app_cxx_base, "-c", str(app_inc / "startup.cpp"), "-o", str(startup_obj)],
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=120,
    )
    if res_st.returncode != 0:
        raise RuntimeError(f"Glimmer 1.5 startup.cpp compile failed ({res_st.returncode}):\n{res_st.stderr[-3000:]}")
    orig_startup_path = Path(
        next(
            v
            for k, v in remap.items()
            if "faf1b0481fd3a1c7-startup-5d35a1482afb3b4d8f59.o" in v
            or "faf1b0481fd3a1c7-startup-5d35a1482afb3b4d8f59.o" in k
        )
    )
    miss_st = base._defined_external_symbols(nm_exe, orig_startup_path, env) - base._defined_external_symbols(
        nm_exe, startup_obj, env
    )
    if miss_st:
        raise RuntimeError(f"Glimmer 1.5 startup object missing required symbols: {sorted(miss_st)}")

    # 0b. Glimmer 1.5 preinit bootstrap journal object (/app0/glimmer15-runtime/entry-b* before main()).
    bootstrap_src = prov / "R1-source-513952a2b79853db/native-bootstrap-completed-stage.private.cpp"
    bootstrap_cpp = out_dir / "glimmer15_api_bootstrap.private.cpp"
    bootstrap_cpp.write_text(bootstrap_src.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    bootstrap_obj = out_dir / "glimmer15_api_bootstrap.o"
    res_bs = subprocess.run(
        [*app_cxx_base, "-I", str(bootstrap_src.parent), "-c", str(bootstrap_cpp), "-o", str(bootstrap_obj)],
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=120,
    )
    if res_bs.returncode != 0:
        raise RuntimeError(f"Glimmer 1.5 bootstrap compile failed ({res_bs.returncode}):\n{res_bs.stderr[-3000:]}")
    if b"/app0/glimmer15-runtime/entry-b" not in bootstrap_obj.read_bytes():
        raise RuntimeError("Compiled bootstrap_obj is missing /app0/glimmer15-runtime/entry-b prefix")
    orig_bootstrap_path = Path(
        next(
            v
            for k, v in remap.items()
            if "cf76573079bc82eb-native-bootstrap-boot-qualified.o" in v
            or "cf76573079bc82eb-native-bootstrap-boot-qualified.o" in k
        )
    )
    miss_bs = base._defined_external_symbols(nm_exe, orig_bootstrap_path, env) - base._defined_external_symbols(
        nm_exe, bootstrap_obj, env
    )
    if miss_bs:
        raise RuntimeError(f"Glimmer 1.5 bootstrap object missing required symbols: {sorted(miss_bs)}")

    # 0c. Glimmer 1.5 external shader session object (/app0/glimmer15-runtime/shader-storage-<sha>.bin).
    shader_session_cpp = out_dir / "glimmer15_api_shader_file_session.private.cpp"
    shader_session_cpp.write_text(
        resident_shader_integrity.session_source((app_inc / "shader_file_session.cpp").read_text(encoding="utf-8")),
        encoding="utf-8",
        newline="\n",
    )
    shader_session_obj = out_dir / "glimmer15_api_shader_session.o"
    res_ss = subprocess.run(
        [*app_cxx_base, "-c", str(shader_session_cpp), "-o", str(shader_session_obj)],
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=120,
    )
    if res_ss.returncode != 0:
        raise RuntimeError(f"Glimmer 1.5 shader session compile failed ({res_ss.returncode}):\n{res_ss.stderr[-3000:]}")
    if b"/app0/glimmer15-runtime/shader-storage-" not in shader_session_obj.read_bytes():
        raise RuntimeError("Compiled shader_session_obj is missing /app0/glimmer15-runtime/shader-storage- prefix")
    orig_shader_session_path = Path(
        next(
            v
            for k, v in remap.items()
            if "a4a1f0ff1a7056db-budget6.o" in v or "a4a1f0ff1a7056db-budget6.o" in k
        )
    )
    miss_ss = base._defined_external_symbols(nm_exe, orig_shader_session_path, env) - base._defined_external_symbols(
        nm_exe, shader_session_obj, env
    )
    if miss_ss:
        raise RuntimeError(f"Glimmer 1.5 shader session object missing required symbols: {sorted(miss_ss)}")

    # 0c1b. Glimmer 1.5 shader_assets object.
    shader_assets_cpp = out_dir / "glimmer15_api_shader_assets.private.cpp"
    shader_assets_src = additional_shader_source.transform(
        (app_inc / "shader_assets.cpp").read_text(encoding="utf-8")
    ).replace('#include "../thirdparty/zlib/zlib.h"', '#include "zlib.h"')
    shader_assets_cpp.write_text(shader_assets_src, encoding="utf-8", newline="\n")
    shader_assets_obj = out_dir / "glimmer15_api_shader_assets.o"
    res_sa = subprocess.run(
        [
            *app_cxx_base,
            "-I",
            str(ROOT / "native/thirdparty/zlib"),
            "-c",
            str(shader_assets_cpp),
            "-o",
            str(shader_assets_obj),
        ],
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=120,
    )
    if res_sa.returncode != 0:
        raise RuntimeError(f"Glimmer 1.5 shader assets compile failed ({res_sa.returncode}):\n{res_sa.stderr[-3000:]}")
    orig_shader_assets_path = Path(
        next(
            v
            for k, v in remap.items()
            if "6c25ab61460a459e-budget5.o" in v or "6c25ab61460a459e-budget5.o" in k
        )
    )
    miss_sa = base._defined_external_symbols(nm_exe, orig_shader_assets_path, env) - base._defined_external_symbols(
        nm_exe, shader_assets_obj, env
    )
    if miss_sa:
        raise RuntimeError(f"Glimmer 1.5 shader assets object missing required symbols: {sorted(miss_sa)}")

    # 0c2. Glimmer 1.5 mapped_source owner object (7,072B Q8_0 / 13,312B BF16 token_embd ImmutableRowCache).
    glimmer_reader_hdr = out_dir / "glimmer15_mapped_source_reader.private.h"
    glimmer_reader_hdr.write_text(
        generate_glimmer15_mapped_source_reader_header((app_inc / "mapped_source.h").read_text(encoding="utf-8")),
        encoding="utf-8",
        newline="\n",
    )
    glimmer_owner_cpp = out_dir / "glimmer15_api_mapped_source.private.cpp"
    glimmer_owner_cpp.write_text(
        (app_inc / "glimmer15_mapped_source.cpp").read_text(encoding="utf-8"),
        encoding="utf-8",
        newline="\n",
    )
    glimmer_owner_obj = out_dir / "glimmer15_api_owner.o"
    res_ow = subprocess.run(
        [*app_cxx_base, "-I", str(out_dir), "-I", str(p1_dir), "-c", str(glimmer_owner_cpp), "-o", str(glimmer_owner_obj)],
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=120,
    )
    if res_ow.returncode != 0:
        raise RuntimeError(
            f"Glimmer 1.5 mapped_source owner compile failed ({res_ow.returncode}):\n{res_ow.stderr[-4000:]}"
        )
    if b"qwen-Q2-bundle-probe-" in glimmer_owner_obj.read_bytes() or b"qwen-full-bundles-" in glimmer_owner_obj.read_bytes():
        raise RuntimeError("Compiled glimmer_owner_obj still references legacy Qwen3.8 bundle paths")

    # 0d. Glimmer 1.5 libllama archive overlay:
    #   1) tokenizer.ggml.pre == "inkling2" (GPT-4o regex + ignore_merges = true) in llama-vocab.cpp.o
    #   2) Final-layer (il == n_layer - 1) pre-wqkv_gate/wo inp_out_ids logit cropping in muse-glimmer.cpp
    orig_libllama_path = Path(
        next(
            v
            for k, v in remap.items()
            if "5068d29839697c48-libllama.a" in v or "5068d29839697c48-libllama.a" in k
        )
    )
    vocab_work_dir = out_dir / "llama_glimmer15_overlay"
    vocab_work_dir.mkdir(parents=True, exist_ok=True)
    vocab_src_text = (llama_src / "src/llama-vocab.cpp").read_text(encoding="utf-8")
    if 'tokenizer_pre == "inkling2"' not in vocab_src_text:
        old_gpt4o_vocab = (
            '                tokenizer_pre == "talkie") {\n'
            "                pre_type = LLAMA_VOCAB_PRE_TYPE_GPT4O;\n"
            "                clean_spaces = false;"
        )
        new_inkling2_vocab = (
            old_gpt4o_vocab
            + "\n            } else if (\n"
            '                tokenizer_pre == "inkling2") {\n'
            "                pre_type = LLAMA_VOCAB_PRE_TYPE_GPT4O;\n"
            "                special_bos_id = LLAMA_TOKEN_NULL;\n"
            "                clean_spaces = false;\n"
            "                ignore_merges = true;"
        )
        vocab_src_text = base._require_replace(
            vocab_src_text, old_gpt4o_vocab, new_inkling2_vocab, "glimmer15_inkling2_vocab_pre_tokenizer"
        )
    if 't.first == "<|eom|>"' not in vocab_src_text:
        vocab_src_text = base._require_replace(
            vocab_src_text,
            'if (t.first == "<|channel|>" || t.first == "<|message|>" || t.first == "<|start|>" || t.first == "<|constrain|>") {',
            'if (t.first == "<|channel|>" || t.first == "<|message|>" || t.first == "<|start|>" || t.first == "<|constrain|>" || t.first == "<|eom|>") {',
            "glimmer15_eom_user_defined_for_gbnf",
        )
    patched_vocab_cpp = vocab_work_dir / "glimmer15_llama_vocab.private.cpp"
    patched_vocab_cpp.write_text(vocab_src_text, encoding="utf-8", newline="\n")
    patched_vocab_obj = vocab_work_dir / "llama-vocab.cpp.o"

    cc_llama_unit_base = [
        str(llvm_bin / "clang++.exe"),
        "--no-default-config",
        "--target=x86_64-sie-ps5",
        "-DGGML_USE_CPU",
        "-DGGML_USE_VULKAN",
        "-fno-stack-protector",
        "-fno-plt",
        "-femulated-tls",
        "-fdenormal-fp-math=ieee",
        "-fvisibility-nodllstorageclass=default",
        "-isysroot",
        str(sdk_root),
        "-nostdinc++",
        "-isystem",
        str(sdk_inc / "c++/v1"),
        "-isystem",
        str(sdk_inc),
        "-std=c++17",
        "-fexceptions",
        "-fcxx-exceptions",
        "-frtti",
        "-O3",
        "-DNDEBUG",
        "-fPIC",
        "-I",
        str(llama_src / "src"),
        "-I",
        str(llama_src / "include"),
        "-I",
        str(llama_src / "ggml/include"),
    ]
    res_voc = subprocess.run(
        [*cc_llama_unit_base, "-c", str(patched_vocab_cpp), "-o", str(patched_vocab_obj)],
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=180,
    )
    if res_voc.returncode != 0:
        raise RuntimeError(f"Glimmer 1.5 llama-vocab.cpp compile failed ({res_voc.returncode}):\n{res_voc.stderr[-3000:]}")
    if b"inkling2\x00" not in patched_vocab_obj.read_bytes():
        raise RuntimeError("Compiled llama-vocab.cpp.o is missing 'inkling2' pre-tokenizer literal")

    orig_vocab_extract = vocab_work_dir / "orig-llama-vocab.cpp.o"
    res_ext = subprocess.run(
        [str(ar_exe), "p", str(orig_libllama_path), "llama-vocab.cpp.o"],
        env=env,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        timeout=60,
    )
    if res_ext.returncode != 0 or not res_ext.stdout:
        raise RuntimeError("Failed to extract baseline llama-vocab.cpp.o from libllama.a")
    orig_vocab_extract.write_bytes(res_ext.stdout)
    miss_voc = base._defined_external_symbols(nm_exe, orig_vocab_extract, env) - base._defined_external_symbols(
        nm_exe, patched_vocab_obj, env
    )
    if miss_voc:
        raise RuntimeError(f"Patched llama-vocab.cpp.o missing required symbols: {sorted(miss_voc)}")

    # Plan C: Patch src/llama-kv-cache.cpp to stage KQ mask rows in L1/L2-cached CPU RAM before sequential AVX2 WC copy,
    # eliminating 100% of uncached Vulkan_Host Write-Combined reads during 16K-64K prefill and multi-column verification.
    kv_src_raw = (llama_src / "src/llama-kv-cache.cpp").read_text(encoding="utf-8")
    kv_src_raw = base._require_replace(
        kv_src_raw,
        "#include <algorithm>\n",
        "#include <algorithm>\n#include <atomic>\n#include <mutex>\n"
        "static std::atomic<llama_pos> g_qwen_tree_prefix_end_pos{-1};\n"
        'extern "C" __attribute__((visibility("default"))) void qwen_kv_set_tree_prefix_end_pos(llama_pos pos) noexcept {\n'
        "    g_qwen_tree_prefix_end_pos.store(pos, std::memory_order_relaxed);\n"
        "}\n"
        "namespace {\n"
        "struct GlimmerTree16CacheMap {\n"
        "    llama_kv_cache * kv          = nullptr;\n"
        "    const void     * v_cells_key = nullptr;\n"
        "    llama_seq_id     seq_id      = -1;\n"
        "    llama_pos        base_pos    = -1;\n"
        "    uint32_t         n_nodes     = 0u;\n"
        "    uint32_t         cell_idx[16]{};\n"
        "};\n"
        "struct GlimmerTree16GlobalState {\n"
        "    std::atomic<bool>     active{false};\n"
        "    llama_seq_id          seq_id     = 0;\n"
        "    llama_pos             base_pos   = -1;\n"
        "    uint32_t              n_nodes    = 0u;\n"
        "    uint16_t              anc_mask[16]{};\n"
        "    uint16_t              spine_mask = 1u;\n"
        "    std::mutex            mtx;\n"
        "    GlimmerTree16CacheMap maps[8]{};\n"
        "};\n"
        "static GlimmerTree16GlobalState g_qwen_tree16;\n"
        "static void qwen_tree16_record_cells(llama_kv_cache * kv, const void * v_cells_key, llama_seq_id seq_id, llama_pos base_pos, uint32_t n_nodes, const uint32_t * idxs) noexcept {\n"
        "    if (!kv || !v_cells_key || !idxs || n_nodes < 2u || n_nodes > 16u) return;\n"
        "    std::lock_guard<std::mutex> lk(g_qwen_tree16.mtx);\n"
        "    int slot = -1;\n"
        "    for (int i = 0; i < 8; ++i) {\n"
        "        if (g_qwen_tree16.maps[i].kv == kv && g_qwen_tree16.maps[i].seq_id == seq_id) { slot = i; break; }\n"
        "        if (slot < 0 && (g_qwen_tree16.maps[i].kv == nullptr || g_qwen_tree16.maps[i].n_nodes == 0u)) slot = i;\n"
        "    }\n"
        "    if (slot < 0) slot = 0;\n"
        "    auto & m      = g_qwen_tree16.maps[slot];\n"
        "    m.kv          = kv;\n"
        "    m.v_cells_key = v_cells_key;\n"
        "    m.seq_id      = seq_id;\n"
        "    m.base_pos    = base_pos;\n"
        "    m.n_nodes     = n_nodes;\n"
        "    for (uint32_t c = 0u; c < n_nodes; ++c) m.cell_idx[c] = idxs[c];\n"
        "}\n"
        "static bool qwen_tree16_get_map_by_cells(const void * v_cells_key, llama_seq_id want_seq, GlimmerTree16CacheMap * out_m) noexcept {\n"
        "    if (!v_cells_key || !out_m) return false;\n"
        "    std::lock_guard<std::mutex> lk(g_qwen_tree16.mtx);\n"
        "    for (int i = 0; i < 8; ++i) {\n"
        "        const auto & m = g_qwen_tree16.maps[i];\n"
        "        if (m.v_cells_key == v_cells_key && m.n_nodes >= 2u && m.base_pos >= 0 && (want_seq < 0 || m.seq_id == want_seq)) {\n"
        "            *out_m = m;\n"
        "            return true;\n"
        "        }\n"
        "    }\n"
        "    return false;\n"
        "}\n"
        "static void qwen_tree16_invalidate_kv_from(const llama_kv_cache * kv, llama_seq_id seq_id, llama_pos p0) noexcept {\n"
        "    std::lock_guard<std::mutex> lk(g_qwen_tree16.mtx);\n"
        "    for (int i = 0; i < 8; ++i) {\n"
        "        auto & m = g_qwen_tree16.maps[i];\n"
        "        if (m.kv == kv && m.n_nodes > 0u && (seq_id < 0 || m.seq_id == seq_id) && (p0 < 0 || p0 <= m.base_pos)) {\n"
        "            m.n_nodes  = 0u;\n"
        "            m.base_pos = -1;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "} // namespace\n"
        'extern "C" __attribute__((visibility("default"))) bool qwen_kv_is_tree16_active() noexcept {\n'
        "    return g_qwen_tree16.active.load(std::memory_order_acquire);\n"
        "}\n"
        'extern "C" __attribute__((visibility("default"))) void qwen_kv_arm_tree16(\n'
        "    llama_seq_id seq_id, llama_pos base_pos, uint32_t n_nodes, const uint16_t * anc_mask16, uint16_t spine_mask16) noexcept\n"
        "{\n"
        "    if (!anc_mask16 || base_pos < 0 || n_nodes < 2u || n_nodes > 16u) {\n"
        "        g_qwen_tree16.active.store(false, std::memory_order_release);\n"
        "        return;\n"
        "    }\n"
        "    {\n"
        "        std::lock_guard<std::mutex> lk(g_qwen_tree16.mtx);\n"
        "        g_qwen_tree16.seq_id     = seq_id;\n"
        "        g_qwen_tree16.base_pos   = base_pos;\n"
        "        g_qwen_tree16.n_nodes    = n_nodes;\n"
        "        g_qwen_tree16.spine_mask = spine_mask16;\n"
        "        for (uint32_t i = 0u; i < n_nodes; ++i) g_qwen_tree16.anc_mask[i] = anc_mask16[i];\n"
        "        for (uint32_t i = n_nodes; i < 16u; ++i) g_qwen_tree16.anc_mask[i] = 0u;\n"
        "        for (int i = 0; i < 8; ++i) {\n"
        "            if (g_qwen_tree16.maps[i].seq_id == seq_id) {\n"
        "                g_qwen_tree16.maps[i].n_nodes  = 0u;\n"
        "                g_qwen_tree16.maps[i].base_pos = -1;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    g_qwen_tree16.active.store(true, std::memory_order_release);\n"
        "}\n"
        'extern "C" __attribute__((visibility("default"))) void qwen_kv_disarm_tree16() noexcept {\n'
        "    g_qwen_tree16.active.store(false, std::memory_order_release);\n"
        "}\n"
        "namespace {\n"
        "struct GlimmerActiveKqMaskSpan {\n"
        "    const void * data = nullptr;\n"
        "    uint32_t orig_kv  = 0u;\n"
        "    uint32_t n_q      = 0u;\n"
        "    uint32_t c0       = 0u;\n"
        "    uint32_t slice_kv = 0u;\n"
        "};\n"
        "static std::mutex g_qwen_kq_span_mtx;\n"
        "static GlimmerActiveKqMaskSpan g_qwen_kq_spans[8]{};\n"
        "static GlimmerActiveKqMaskSpan g_qwen_kq_kind_spans[2]{};\n"
        "} // namespace\n"
        'extern "C" __attribute__((visibility("default"))) void qwen_kv_set_kq_mask_span(\n'
        "    const void * mask_data, uint32_t orig_kv, uint32_t n_q, uint32_t c0, uint32_t slice_kv) noexcept\n"
        "{\n"
        "    if (!mask_data) return;\n"
        "    const uint32_t kind_slot     = (orig_kv >> 31u) & 1u;\n"
        "    const uint32_t clean_orig_kv = orig_kv & 0x7FFFFFFFu;\n"
        "    std::lock_guard<std::mutex> lk(g_qwen_kq_span_mtx);\n"
        "    if (slice_kv == 0u) {\n"
        "        g_qwen_kq_kind_spans[kind_slot] = {};\n"
        "    } else {\n"
        "        g_qwen_kq_kind_spans[kind_slot] = { mask_data, clean_orig_kv, n_q, c0, slice_kv };\n"
        "    }\n"
        "    int free_slot = 0;\n"
        "    for (int i = 0; i < 8; ++i) {\n"
        "        if (g_qwen_kq_spans[i].data == mask_data) {\n"
        "            if (slice_kv == 0u) {\n"
        "                g_qwen_kq_spans[i] = {};\n"
        "            } else {\n"
        "                g_qwen_kq_spans[i] = { mask_data, clean_orig_kv, n_q, c0, slice_kv };\n"
        "            }\n"
        "            return;\n"
        "        }\n"
        "        if (g_qwen_kq_spans[i].data == nullptr) {\n"
        "            free_slot = i;\n"
        "        }\n"
        "    }\n"
        "    if (slice_kv > 0u) {\n"
        "        g_qwen_kq_spans[free_slot] = { mask_data, clean_orig_kv, n_q, c0, slice_kv };\n"
        "    }\n"
        "}\n"
        'extern "C" __attribute__((visibility("default"))) bool qwen_kv_get_kq_mask_span(\n'
        "    const void * mask_data, uint32_t orig_kv, uint32_t n_q, uint32_t * out_c0, uint32_t * out_slice_kv) noexcept\n"
        "{\n"
        "    if (!mask_data || !out_c0 || !out_slice_kv) return false;\n"
        "    const uint32_t kind_slot     = (orig_kv >> 31u) & 1u;\n"
        "    const uint32_t clean_orig_kv = orig_kv & 0x7FFFFFFFu;\n"
        "    auto validate_span = [&](const GlimmerActiveKqMaskSpan & e) -> bool {\n"
        "        if (e.orig_kv == clean_orig_kv && e.n_q == n_q && e.slice_kv >= 64u &&\n"
        "            e.slice_kv < clean_orig_kv && (e.c0 % 64u) == 0u && (e.slice_kv % 64u) == 0u &&\n"
        "            e.c0 + e.slice_kv <= clean_orig_kv) {\n"
        "            *out_c0       = e.c0;\n"
        "            *out_slice_kv = e.slice_kv;\n"
        "            return true;\n"
        "        }\n"
        "        return false;\n"
        "    };\n"
        "    std::lock_guard<std::mutex> lk(g_qwen_kq_span_mtx);\n"
        "    for (int i = 0; i < 8; ++i) {\n"
        "        const auto & e = g_qwen_kq_spans[i];\n"
        "        if (e.data == mask_data) {\n"
        "            return validate_span(e);\n"
        "        }\n"
        "    }\n"
        "    if (g_qwen_kq_kind_spans[kind_slot].data != nullptr) {\n"
        "        return validate_span(g_qwen_kq_kind_spans[kind_slot]);\n"
        "    }\n"
        "    return false;\n"
        "}\n",
        "glimmer15_kv_cache_tree_prefix_global",
    )
    kv_src_raw = base._require_replace(
        kv_src_raw,
        """    if (seq_id >= 0) {
        auto & cells = v_cells[seq_to_stream[seq_id]];
        auto & head  = v_heads[seq_to_stream[seq_id]];

        uint32_t new_head = cells.size();

        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.pos_in(i, p0, p1)) {
                continue;
            }

            if (cells.seq_has(i, seq_id) && cells.seq_rm(i, seq_id)) {
                if (new_head == cells.size()) {
                    new_head = i;
                }
            }
        }

        // If we freed up a slot, set head to it so searching can start there.
        if (new_head != cells.size() && new_head < head) {
            head = new_head;
        }
    }""",
        """    if (seq_id >= 0) {
        qwen_tree16_invalidate_kv_from(this, seq_id, p0);
        auto & cells = v_cells[seq_to_stream[seq_id]];
        auto & head  = v_heads[seq_to_stream[seq_id]];
        uint32_t new_head = cells.size();
        const auto & sp = cells.seq_pos_get(seq_id);
        static thread_local std::vector<uint32_t> tl_rm_idxs;
        tl_rm_idxs.clear();
        for (auto it = sp.lower_bound({ p0, 0u }); it != sp.end() && it->first < p1; ++it) {
            tl_rm_idxs.push_back(it->second);
        }
        for (const uint32_t i : tl_rm_idxs) {
            if (cells.seq_has(i, seq_id) && cells.seq_rm(i, seq_id)) {
                if (i < new_head) {
                    new_head = i;
                }
            }
        }
        if (new_head != cells.size() && new_head < head) {
            head = new_head;
        }
    }""",
        "glimmer15_kv_cache_fast_seq_rm",
    )
    kv_src_raw = base._require_replace(
        kv_src_raw,
        """        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.pos_in(i, p0, p1)) {
                continue;
            }

            if (cells.seq_has(i, seq_id_src)) {
                cells.seq_add(i, seq_id_dst);
            }
        }""",
        """        const auto & sp = cells.seq_pos_get(seq_id_src);
        for (auto it = sp.lower_bound({ p0, 0u }); it != sp.end() && it->first < p1; ++it) {
            const uint32_t i = it->second;
            if (!cells.seq_has(i, seq_id_dst)) {
                cells.seq_add(i, seq_id_dst);
            }
        }""",
        "glimmer15_kv_cache_fast_seq_cp",
    )
    kv_src_raw = base._require_replace(
        kv_src_raw,
        """llama_pos llama_kv_cache::seq_pos_min(llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->seq_pos_min(seq_id);
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_min(seq_id);
}

llama_pos llama_kv_cache::seq_pos_max(llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->seq_pos_max(seq_id);
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_max(seq_id);
}""",
        """llama_pos llama_kv_cache::seq_pos_min(llama_seq_id seq_id) const {
    if (other) {
        return other->seq_pos_min(seq_id);
    }
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    const auto & cells = v_cells[seq_to_stream[seq_id]];
    const llama_pos tree_pref_end = g_qwen_tree_prefix_end_pos.load(std::memory_order_relaxed);
    if (tree_pref_end > 0 && (seq_id == 1 || seq_id == 2)) {
        const llama_pos p0 = cells.seq_pos_min(0);
        const llama_pos ps = cells.seq_pos_min(seq_id);
        if (p0 >= 0 && p0 < tree_pref_end) {
            return (ps >= 0 && ps < p0) ? ps : p0;
        }
    }
    return cells.seq_pos_min(seq_id);
}

llama_pos llama_kv_cache::seq_pos_max(llama_seq_id seq_id) const {
    if (other) {
        return other->seq_pos_max(seq_id);
    }
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    const auto & cells = v_cells[seq_to_stream[seq_id]];
    const llama_pos tree_pref_end = g_qwen_tree_prefix_end_pos.load(std::memory_order_relaxed);
    if (tree_pref_end > 0 && (seq_id == 1 || seq_id == 2)) {
        const llama_pos ps = cells.seq_pos_max(seq_id);
        const llama_pos p0 = cells.seq_pos_max(0);
        if (p0 >= 0) {
            const llama_pos p0_cap = std::min<llama_pos>(p0, tree_pref_end - 1);
            return std::max<llama_pos>(ps, p0_cap);
        }
    }
    return cells.seq_pos_max(seq_id);
}""",
        "glimmer15_kv_cache_tree_seq_pos_bounds",
    )
    kv_src_raw = base._require_replace(
        kv_src_raw,
        """                        // SWA mask
                        if (llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(seq_id_cell) + 1)) {
                            can_use = true;
                        }""",
        """                        // SWA mask (preserve shared prefix cells during zero-seq_cp speculative tree steps)
                        const llama_pos tree_pref_end_fs = g_qwen_tree_prefix_end_pos.load(std::memory_order_relaxed);
                        const llama_pos t16_end_fs = g_qwen_tree16.active.load(std::memory_order_relaxed) ? g_qwen_tree16.base_pos : -1;
                        const llama_pos guard_end_fs = (t16_end_fs >= 0 && (tree_pref_end_fs < 0 || t16_end_fs < tree_pref_end_fs)) ? t16_end_fs : tree_pref_end_fs;
                        if ((guard_end_fs < 0 || pos_cell < guard_end_fs - (int32_t) n_swa - 16) &&
                            llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(seq_id_cell) + 1)) {
                            can_use = true;
                        }""",
        "glimmer15_kv_cache_tree_find_slot_swa_guard",
    )
    kv_src_raw = base._require_replace(
        kv_src_raw,
        """    // move the head at the end of the slot
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        auto & head = v_heads[sinfo.strm[s]];

        head = sinfo.idxs[s].back() + 1;
    }
}""",
        """    // move the head at the end of the slot
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        auto & head = v_heads[sinfo.strm[s]];

        head = sinfo.idxs[s].back() + 1;
    }
    if (g_qwen_tree16.active.load(std::memory_order_acquire) &&
        sinfo.n_stream() == 1 &&
        ubatch.n_tokens == g_qwen_tree16.n_nodes &&
        sinfo.size() == g_qwen_tree16.n_nodes &&
        ubatch.n_tokens >= 2u && ubatch.n_tokens <= 16u &&
        ubatch.seq_id[0][0] == g_qwen_tree16.seq_id &&
        ubatch.pos[0] == g_qwen_tree16.base_pos) {
        qwen_tree16_record_cells(this, &this->v_cells, g_qwen_tree16.seq_id, g_qwen_tree16.base_pos, ubatch.n_tokens, sinfo.idxs[0].data());
    }
}""",
        "glimmer15_kv_cache_tree16_apply_ubatch_record",
    )
    kv_old_block = """    for (uint32_t s = 0; s < n_stream; ++s) {
        // bookkeeping of the KQ mask cells that could change for other tokens of the same sequence
        std::unordered_map<llama_seq_id, uint32_t>              seq_srct;
        std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idxs;

        for (uint32_t ii = 0; ii < n_tps; ++ii) {
            const uint32_t i = s*n_tps + ii;

            const llama_seq_id seq_id = ubatch->seq_id[i][0];

            const auto & cells = v_cells.at(seq_to_stream[seq_id]);

                  llama_pos p0 = -1;
            const llama_pos p1 = ubatch->pos[i];

            // for M-RoPE
            const llama_pos p1_x = is_2d ? ubatch->pos[i + ubatch->n_tokens*2] : 0;
            const llama_pos p1_y = is_2d ? ubatch->pos[i + ubatch->n_tokens]   : 0;

            const uint64_t idst = n_kv*i;

            // for tokens of the same sequence, the mask is mostly the same, so we can reuse it
            // the only cells that could change are the ones that are with similar positions as the
            //   ones in the batch (i.e. due to causal masking, SWA, etc.)
            // keep track of those cells and shortcut the loop to save time
            // note: this optimization is not compatible with Alibi position encoding
            // ref:  https://github.com/ggml-org/llama.cpp/pull/18842
            bool prev = false;

            auto & idxs = seq_idxs[seq_id];

            if (!alibi) {
                if (seq_srct.find(seq_id) != seq_srct.end()) {
                    const uint32_t srct = seq_srct[seq_id];

                    const uint64_t idst_prev = n_kv*srct;

                    std::copy(data + idst_prev, data + idst_prev + n_kv, data + idst);

                    prev = true;
                } else {
                    idxs.clear();
                    idxs.reserve(ubatch->n_tokens + n_swa + 32);

                    seq_srct[seq_id] = i;
                }
            }

            for (uint32_t jj = 0; jj < n_kv; ++jj) {
                uint32_t j = jj;

                // we have an exiting mask for this sequence -> update just seq_idxs
                if (!alibi) {
                    if (prev) {
                        if (jj >= idxs.size()) {
                            break;
                        }

                        j = idxs[jj];
                    }
                }

                if (cells.is_empty(j)) {
                    goto skip;
                }

                // mask the token if not the same sequence
                if (!cells.seq_has(j, seq_id)) {
                    goto skip;
                }

                p0 = cells.pos_get(j);

                if (!alibi) {
                    if (!prev) {
                        // record all cells for which: p0 >= seq_pos_min[seq_id] - n_swa - 32
                        if (p0 + (int32_t) (n_swa + 32) >= seq_pos_min[seq_id]) {
                            idxs.push_back(j);
                        }
                    }
                }

                if (causal) {
                    // mask future tokens
                    if (p0 > p1) {
                        goto skip;
                    }

                    // M-RoPE causal mask
                    if (is_2d) {
                        if (p0 == p1) {
                            const auto & p0_ext = cells.ext_get(j);

                            if (p0_ext.is_2d_gt(p1_x, p1_y)) {
                                goto skip;
                            }
                        }
                    }
                }

                // apply SWA if any
                if (swa) {
                    // see llama_non_causal_type
                    const bool in_span = !causal && args.hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_FULL && p0 >= seq_pos_min[seq_id];
                    if (!in_span && llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                        goto skip;
                    }
                }

                if (alibi) {
                    data[idst + j] = llama_cast<T>(static_cast<float>(-std::abs(p0 - p1)));
                } else {
                    data[idst + j] = mask_keep;
                }

                continue;
skip:
                data[idst + j] = mask_drop;
            }
        }
    }"""
    kv_new_block = """    static thread_local std::vector<uint8_t> tl_kq_row_cache_bytes;
    const uint32_t kq_kind_tag = swa ? 0x80000000u : 0u;
    qwen_kv_set_kq_mask_span(data, kq_kind_tag, 0u, 0u, 0u);
    const llama_pos tree_pref_end = g_qwen_tree_prefix_end_pos.load(std::memory_order_relaxed);
    GlimmerTree16CacheMap t16_local{};
    const llama_seq_id q_sid0 = (n_tps > 0u) ? ubatch->seq_id[0][0] : 0;
    const llama_seq_id want_t16_seq = (q_sid0 == 1 || q_sid0 == 2) ? 0 : q_sid0;
    const bool have_t16_map = qwen_tree16_get_map_by_cells(&v_cells, want_t16_seq, &t16_local);
    const bool is_t16_ubatch =
        have_t16_map &&
        g_qwen_tree16.active.load(std::memory_order_acquire) &&
        n_stream == 1u &&
        n_tps == t16_local.n_nodes &&
        ubatch->seq_id[0][0] == t16_local.seq_id &&
        ubatch->pos[0] == t16_local.base_pos;
    uint16_t t16_anc_local[16]{};
    const uint16_t t16_spine_local = g_qwen_tree16.spine_mask;
    if (is_t16_ubatch) {
        for (uint32_t c = 0u; c < t16_local.n_nodes; ++c) {
            t16_anc_local[c] = g_qwen_tree16.anc_mask[c];
        }
    }

    uint32_t active_c0       = 0u;
    uint32_t active_c1       = static_cast<uint32_t>(n_kv);
    uint32_t active_slice_kv = static_cast<uint32_t>(n_kv);
    bool     pack_compact_kv = false;
    bool     can_track_span  = false;
    llama_pos span_p1_min    = 0;
    llama_pos span_p1_max    = INT32_MIN;
    if (!alibi && !is_2d && causal && sizeof(T) == 2u && n_stream == 1 && n_tps >= 64 && n_kv > 64 && (n_kv % 64) == 0) {
        uint64_t b_seq_mask = 0ull;
        bool     b_seq_ok   = true;
        for (uint32_t ii = 0u; ii < static_cast<uint32_t>(n_tps); ++ii) {
            if (ubatch->pos[ii] > span_p1_max) span_p1_max = ubatch->pos[ii];
            const llama_seq_id sid = ubatch->seq_id[ii][0];
            if (sid >= 0 && sid < 64) {
                b_seq_mask |= (1ull << uint32_t(sid));
            } else {
                b_seq_ok = false;
            }
        }
        if (b_seq_ok && b_seq_mask != 0ull && (b_seq_mask & (b_seq_mask - 1ull)) == 0ull) {
            const llama_seq_id only_sid = static_cast<llama_seq_id>(__builtin_ctzll(b_seq_mask));
            span_p1_min    = seq_pos_min[only_sid];
            can_track_span = true;
        }
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        std::unordered_map<llama_seq_id, uint32_t>              seq_slot_map;
        std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idxs;
        uint32_t next_seq_slot = 0u;

        if (!alibi && n_kv > 0) {
            uint32_t distinct_seqs = 0u;
            uint64_t seen_mask = 0ull;
            for (uint32_t ii = 0; ii < n_tps; ++ii) {
                const llama_seq_id sid = ubatch->seq_id[s*n_tps + ii][0];
                if (sid >= 0 && sid < 64) {
                    const uint64_t bit = 1ull << uint32_t(sid);
                    if ((seen_mask & bit) == 0ull) {
                        seen_mask |= bit;
                        ++distinct_seqs;
                    }
                } else {
                    ++distinct_seqs;
                }
            }
            const size_t need_bytes = size_t(std::max<uint32_t>(1u, distinct_seqs)) * size_t(n_kv) * sizeof(T);
            if (tl_kq_row_cache_bytes.size() < need_bytes) {
                tl_kq_row_cache_bytes.resize(need_bytes);
            }
        }

        for (uint32_t ii = 0; ii < n_tps; ++ii) {
            const uint32_t i = s*n_tps + ii;

            const llama_seq_id seq_id = ubatch->seq_id[i][0];

            const auto & cells = v_cells.at(seq_to_stream[seq_id]);

                  llama_pos p0 = -1;
            const llama_pos p1 = ubatch->pos[i];

            const llama_pos p1_x = is_2d ? ubatch->pos[i + ubatch->n_tokens*2] : 0;
            const llama_pos p1_y = is_2d ? ubatch->pos[i + ubatch->n_tokens]   : 0;

            bool prev = false;
            auto & idxs = seq_idxs[seq_id];
            T * row_dst = data + uint64_t(n_kv) * uint64_t(i);

            if (!alibi && n_kv > 0) {
                auto it = seq_slot_map.find(seq_id);
                uint32_t slot_idx = 0u;
                if (it != seq_slot_map.end()) {
                    slot_idx = it->second;
                    prev = true;
                } else {
                    slot_idx = next_seq_slot++;
                    seq_slot_map[seq_id] = slot_idx;
                    idxs.clear();
                    idxs.reserve(ubatch->n_tokens + (swa ? n_swa : 0u) + 32);
                }
                row_dst = reinterpret_cast<T *>(tl_kq_row_cache_bytes.data()) + uint64_t(slot_idx) * uint64_t(n_kv);
            }

            const bool track_now = (can_track_span && ii == 0u && !prev);
            uint32_t   min_j     = UINT32_MAX;
            uint32_t   max_j     = 0u;

            for (uint32_t jj = 0u; jj < static_cast<uint32_t>(n_kv); ++jj) {
                uint32_t j = jj;

                if (!alibi) {
                    if (prev) {
                        if (jj >= idxs.size()) {
                            break;
                        }
                        j = idxs[jj];
                    }
                }

                if (cells.is_empty(j)) {
                    goto skip;
                }

                {
                    bool seq0_inh = false;
                    if (!cells.seq_has(j, seq_id) &&
                        tree_pref_end >= 0 && (seq_id == 1 || seq_id == 2) &&
                        cells.seq_has(j, 0) && cells.pos_get(j) < tree_pref_end) {
                        seq0_inh = true;
                        if (have_t16_map && t16_local.seq_id == 0 && cells.pos_get(j) >= t16_local.base_pos) {
                            int tcol = -1;
                            for (uint32_t c = 0u; c < t16_local.n_nodes; ++c) {
                                if (t16_local.cell_idx[c] == j) { tcol = static_cast<int>(c); break; }
                            }
                            if (tcol < 0 || ((t16_spine_local >> uint32_t(tcol)) & 1u) == 0u) {
                                seq0_inh = false;
                            }
                        }
                    }
                    const bool seq_vis = cells.seq_has(j, seq_id) || seq0_inh;
                    if (!seq_vis) {
                        goto skip;
                    }
                }

                p0 = cells.pos_get(j);

                if (track_now && p0 <= span_p1_max &&
                    (!swa || p0 >= span_p1_min || !llama_hparams::is_masked_swa(n_swa, swa_type, p0, span_p1_min))) {
                    if (min_j == UINT32_MAX) min_j = j;
                    max_j = j;
                }

                if (!alibi) {
                    if (!prev) {
                        if ((is_t16_ubatch && p0 >= t16_local.base_pos) ||
                            p0 + (int32_t) ((swa ? n_swa : 0u) + 32u) >= seq_pos_min[seq_id]) {
                            idxs.push_back(j);
                        }
                    }
                }

                if (is_t16_ubatch && p0 >= t16_local.base_pos) {
                    int tcol = -1;
                    for (uint32_t c = 0u; c < t16_local.n_nodes; ++c) {
                        if (t16_local.cell_idx[c] == j) { tcol = static_cast<int>(c); break; }
                    }
                    if (tcol < 0 || ((t16_anc_local[ii] >> uint32_t(tcol)) & 1u) == 0u) {
                        goto skip;
                    }
                } else if (causal) {
                    if (p0 > p1) {
                        goto skip;
                    }
                    if (is_2d) {
                        if (p0 == p1) {
                            const auto & p0_ext = cells.ext_get(j);
                            if (p0_ext.is_2d_gt(p1_x, p1_y)) {
                                goto skip;
                            }
                        }
                    }
                }

                if (swa) {
                    const bool in_span = !causal && args.hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_FULL && p0 >= seq_pos_min[seq_id];
                    if (!in_span && llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                        goto skip;
                    }
                }

                if (alibi) {
                    row_dst[j] = llama_cast<T>(static_cast<float>(-std::abs(p0 - p1)));
                } else {
                    row_dst[j] = mask_keep;
                }

                continue;
skip:
                row_dst[j] = mask_drop;
            }

            if (track_now) {
                const uint32_t c0 = (min_j == UINT32_MAX) ? 0u : (min_j & ~63u);
                uint32_t       c1 = (min_j == UINT32_MAX)
                    ? 64u
                    : std::min<uint32_t>(static_cast<uint32_t>(n_kv), (max_j + 64u) & ~63u);
                if (c1 <= c0) {
                    c1 = std::min<uint32_t>(static_cast<uint32_t>(n_kv), c0 + 64u);
                }
                const uint32_t sl = c1 - c0;
                if (sl >= 64u && sl < static_cast<uint32_t>(n_kv) && (c0 % 64u) == 0u && (sl % 64u) == 0u) {
                    active_c0       = c0;
                    active_c1       = c1;
                    active_slice_kv = sl;
                    pack_compact_kv = true;
                }
            }

            if (!alibi && n_kv > 0) {
                const uint64_t idst = (pack_compact_kv ? uint64_t(active_slice_kv) : uint64_t(n_kv)) * uint64_t(i);
                if (pack_compact_kv) {
                    std::memcpy(data + idst, row_dst + active_c0, size_t(active_slice_kv) * sizeof(T));
                } else {
                    std::memcpy(data + idst, row_dst, size_t(n_kv) * sizeof(T));
                }
            }
        }
    }
    if (pack_compact_kv) {
        const uint64_t compact_elems = uint64_t(n_tps) * uint64_t(active_slice_kv);
        const uint64_t full_elems    = uint64_t(n_tps) * uint64_t(n_kv);
        if (compact_elems < full_elems) {
            std::fill(data + compact_elems, data + full_elems, mask_drop);
        }
        qwen_kv_set_kq_mask_span(data, static_cast<uint32_t>(n_kv) | kq_kind_tag, static_cast<uint32_t>(n_tps), active_c0, active_slice_kv);
    }"""
    kv_src_patched = base._require_replace(
        kv_src_raw, kv_old_block, kv_new_block, "glimmer15_kv_cache_kq_mask_cached_row_staging"
    )
    kv_hdr_raw = (llama_src / "src/llama-kv-cache.h").read_text(encoding="utf-8")
    kv_hdr_patched = base._require_replace(
        kv_hdr_raw,
        "    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;\n\nprivate:\n    const llama_model & model;",
        "    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;\n"
        "    friend struct GlimmerKvBaseAccessor;\n"
        "    friend struct GlimmerKvTree16CommitHelper;\n\nprivate:\n    const llama_model & model;",
        "glimmer15_kv_cache_hdr_friend_accessor",
    )
    stale_kv_hdr = vocab_work_dir / "llama-kv-cache.h"
    if stale_kv_hdr.exists():
        stale_kv_hdr.unlink()
    (vocab_work_dir / "glimmer15_llama_kv_cache.private.h").write_text(kv_hdr_patched, encoding="utf-8", newline="\n")
    kv_src_patched = base._require_replace(
        kv_src_patched,
        '#include "llama-kv-cache.h"',
        '#include "glimmer15_llama_kv_cache.private.h"',
        "glimmer15_kv_cache_use_private_hdr",
    )
    kv_1m_helpers = """

struct GlimmerKvBaseAccessor {
    static constexpr uint32_t kPageCells = 64u;
    static constexpr uint32_t kFrontierBaseFrame = 240u;

    static bool get_geometry(
        llama_kv_cache * kv,
        uint32_t * out_cells,
        uint32_t * out_layers,
        uint32_t * out_k_row_b,
        uint32_t * out_v_row_b) noexcept
    {
        if (!kv || kv->v_trans || kv->n_stream != 1u || kv->layers.empty()) return false;
        const auto & ly0 = kv->layers[0];
        if (!ly0.k || !ly0.v) return false;
        if (out_cells)   *out_cells   = kv->get_size();
        if (out_layers)  *out_layers  = static_cast<uint32_t>(kv->layers.size());
        if (out_k_row_b) *out_k_row_b = static_cast<uint32_t>(ly0.k->nb[1]);
        if (out_v_row_b) *out_v_row_b = static_cast<uint32_t>(ly0.v->nb[1]);
        return true;
    }

    static int32_t scan_frames(
        llama_kv_cache * kv,
        int32_t * out_pos0,
        uint8_t * out_cnt) noexcept
    {
        if (!kv || !out_pos0 || !out_cnt || kv->n_stream != 1u) return -1;
        const auto & cells = kv->v_cells[0];
        const uint32_t total_cells = cells.size();
        const uint32_t n_frames = total_cells / kPageCells;
        for (uint32_t f = 0u; f < n_frames; ++f) {
            const uint32_t c0 = f * kPageCells;
            uint8_t valid = 0u;
            int32_t first_pos = -1;
            bool contiguous = true;
            for (uint32_t t = 0u; t < kPageCells; ++t) {
                const uint32_t ci = c0 + t;
                if (cells.is_empty(ci) || !cells.seq_has(ci, 0)) {
                    for (uint32_t t2 = t + 1u; t2 < kPageCells; ++t2) {
                        if (!cells.is_empty(c0 + t2) && cells.seq_has(c0 + t2, 0)) {
                            contiguous = false;
                            break;
                        }
                    }
                    break;
                }
                const int32_t p = cells.pos_get(ci);
                if (t == 0u) {
                    first_pos = p;
                } else if (p != first_pos + static_cast<int32_t>(t)) {
                    contiguous = false;
                }
                ++valid;
            }
            out_pos0[f] = contiguous ? first_pos : -2;
            out_cnt[f]  = contiguous ? valid : 0u;
        }
        return static_cast<int32_t>(n_frames);
    }

    static bool read_frame(
        llama_kv_cache * kv,
        uint32_t frame_idx,
        void * dst,
        size_t nbytes) noexcept
    {
        if (!kv || !dst || kv->v_trans || kv->n_stream != 1u || kv->layers.empty()) return false;
        const uint32_t c0 = frame_idx * kPageCells;
        if (c0 + kPageCells > kv->get_size()) return false;
        const size_t k_row = kv->layers[0].k->nb[1];
        const size_t v_row = kv->layers[0].v->nb[1];
        const size_t k_blk = size_t(kPageCells) * k_row;
        const size_t v_blk = size_t(kPageCells) * v_row;
        const size_t need  = kv->layers.size() * (k_blk + v_blk);
        if (nbytes < need) return false;
        auto * out_p = static_cast<uint8_t *>(dst);
        for (size_t li = 0u; li < kv->layers.size(); ++li) {
            const auto & ly = kv->layers[li];
            ggml_backend_tensor_get(ly.k, out_p, size_t(c0) * k_row, k_blk);
            out_p += k_blk;
            ggml_backend_tensor_get(ly.v, out_p, size_t(c0) * v_row, v_blk);
            out_p += v_blk;
        }
        return true;
    }

    static bool write_frame(
        llama_kv_cache * kv,
        uint32_t frame_idx,
        int32_t logical_pos0,
        uint32_t n_valid,
        const void * src,
        size_t nbytes) noexcept
    {
        if (!kv || !src || kv->v_trans || kv->n_stream != 1u || kv->layers.empty()) return false;
        if (logical_pos0 < 0 || n_valid == 0u || n_valid > kPageCells) return false;
        auto & cells = kv->v_cells[0];
        const uint32_t c0 = frame_idx * kPageCells;
        if (c0 + kPageCells > cells.size()) return false;
        const size_t k_row = kv->layers[0].k->nb[1];
        const size_t v_row = kv->layers[0].v->nb[1];
        const size_t k_blk = size_t(kPageCells) * k_row;
        const size_t v_blk = size_t(kPageCells) * v_row;
        const size_t need  = kv->layers.size() * (k_blk + v_blk);
        if (nbytes < need) return false;

        for (uint32_t t = 0u; t < kPageCells; ++t) {
            const uint32_t ci = c0 + t;
            if (!cells.is_empty(ci)) {
                cells.rm(ci);
            }
        }
        const auto * in_p = static_cast<const uint8_t *>(src);
        for (size_t li = 0u; li < kv->layers.size(); ++li) {
            const auto & ly = kv->layers[li];
            ggml_backend_tensor_set(ly.k, in_p, size_t(c0) * k_row, size_t(n_valid) * k_row);
            in_p += k_blk;
            ggml_backend_tensor_set(ly.v, in_p, size_t(c0) * v_row, size_t(n_valid) * v_row);
            in_p += v_blk;
        }
        for (uint32_t t = 0u; t < n_valid; ++t) {
            const uint32_t ci = c0 + t;
            cells.pos_set(ci, static_cast<llama_pos>(logical_pos0 + static_cast<int32_t>(t)));
            cells.seq_add(ci, 0);
        }
        return true;
    }

    static bool evict_frame(
        llama_kv_cache * kv,
        uint32_t frame_idx,
        bool set_head_to_frame) noexcept
    {
        if (!kv || kv->n_stream != 1u) return false;
        auto & cells = kv->v_cells[0];
        const uint32_t c0 = frame_idx * kPageCells;
        if (c0 + kPageCells > cells.size()) return false;
        for (uint32_t t = 0u; t < kPageCells; ++t) {
            const uint32_t ci = c0 + t;
            if (!cells.is_empty(ci)) {
                cells.rm(ci);
            }
        }
        if (set_head_to_frame) {
            kv->v_heads[0] = c0;
        }
        return true;
    }

    static bool compact_frontier_tail(
        llama_kv_cache * kv,
        uint32_t src_frame,
        uint32_t n_partial,
        int32_t logical_pos0) noexcept
    {
        if (!kv || kv->v_trans || kv->n_stream != 1u || kv->layers.empty()) return false;
        if (n_partial == 0u || n_partial >= kPageCells || logical_pos0 < 0) return false;
        auto & cells = kv->v_cells[0];
        const uint32_t src_c0 = src_frame * kPageCells;
        const uint32_t dst_c0 = kFrontierBaseFrame * kPageCells;
        if (src_c0 + kPageCells > cells.size() || dst_c0 + kPageCells > cells.size()) return false;

        if (src_frame != kFrontierBaseFrame) {
            const size_t k_row = kv->layers[0].k->nb[1];
            const size_t v_row = kv->layers[0].v->nb[1];
            const size_t k_cpy = size_t(n_partial) * k_row;
            const size_t v_cpy = size_t(n_partial) * v_row;
            std::vector<uint8_t> tmp(std::max(k_cpy, v_cpy));
            for (size_t li = 0u; li < kv->layers.size(); ++li) {
                const auto & ly = kv->layers[li];
                ggml_backend_tensor_get(ly.k, tmp.data(), size_t(src_c0) * k_row, k_cpy);
                ggml_backend_tensor_set(ly.k, tmp.data(), size_t(dst_c0) * k_row, k_cpy);
                ggml_backend_tensor_get(ly.v, tmp.data(), size_t(src_c0) * v_row, v_cpy);
                ggml_backend_tensor_set(ly.v, tmp.data(), size_t(dst_c0) * v_row, v_cpy);
            }
            for (uint32_t t = 0u; t < kPageCells; ++t) {
                if (!cells.is_empty(src_c0 + t)) cells.rm(src_c0 + t);
                if (!cells.is_empty(dst_c0 + t)) cells.rm(dst_c0 + t);
            }
            for (uint32_t t = 0u; t < n_partial; ++t) {
                cells.pos_set(dst_c0 + t, static_cast<llama_pos>(logical_pos0 + static_cast<int32_t>(t)));
                cells.seq_add(dst_c0 + t, 0);
            }
        } else {
            for (uint32_t t = n_partial; t < kPageCells; ++t) {
                if (!cells.is_empty(dst_c0 + t)) cells.rm(dst_c0 + t);
            }
        }
        kv->v_heads[0] = dst_c0 + n_partial;
        return true;
    }
};

extern "C" __attribute__((visibility("default"))) bool qwen_kv_raw_get_geometry(
    llama_kv_cache * kv, uint32_t * out_cells, uint32_t * out_layers, uint32_t * out_k_row_b, uint32_t * out_v_row_b) noexcept
{
    return GlimmerKvBaseAccessor::get_geometry(kv, out_cells, out_layers, out_k_row_b, out_v_row_b);
}

extern "C" __attribute__((visibility("default"))) int32_t qwen_kv_raw_scan_frames(
    llama_kv_cache * kv, int32_t * out_pos0, uint8_t * out_cnt) noexcept
{
    return GlimmerKvBaseAccessor::scan_frames(kv, out_pos0, out_cnt);
}

extern "C" __attribute__((visibility("default"))) bool qwen_kv_raw_read_frame(
    llama_kv_cache * kv, uint32_t frame_idx, void * dst, size_t nbytes) noexcept
{
    return GlimmerKvBaseAccessor::read_frame(kv, frame_idx, dst, nbytes);
}

extern "C" __attribute__((visibility("default"))) bool qwen_kv_raw_write_frame(
    llama_kv_cache * kv, uint32_t frame_idx, int32_t logical_pos0, uint32_t n_valid, const void * src, size_t nbytes) noexcept
{
    return GlimmerKvBaseAccessor::write_frame(kv, frame_idx, logical_pos0, n_valid, src, nbytes);
}

extern "C" __attribute__((visibility("default"))) bool qwen_kv_raw_evict_frame(
    llama_kv_cache * kv, uint32_t frame_idx, bool set_head_to_frame) noexcept
{
    return GlimmerKvBaseAccessor::evict_frame(kv, frame_idx, set_head_to_frame);
}

extern "C" __attribute__((visibility("default"))) bool qwen_kv_raw_compact_frontier_tail(
    llama_kv_cache * kv, uint32_t src_frame, uint32_t n_partial, int32_t logical_pos0) noexcept
{
    return GlimmerKvBaseAccessor::compact_frontier_tail(kv, src_frame, n_partial, logical_pos0);
}

struct GlimmerKvTree16CommitHelper {
    static void commit_cells(
        llama_kv_cache * kv,
        llama_seq_id seq_id,
        uint32_t n_nodes,
        const uint32_t * cell_idx,
        uint16_t keep_mask) noexcept
    {
        if (!kv || !cell_idx || seq_id < 0 || static_cast<size_t>(seq_id) >= kv->seq_to_stream.size()) return;
        const uint32_t strm = kv->seq_to_stream[seq_id];
        auto & cells = kv->v_cells[strm];
        auto & head  = kv->v_heads[strm];
        uint32_t new_head = cells.size();
        for (uint32_t c = 0u; c < n_nodes && c < 16u; ++c) {
            if (((keep_mask >> c) & 1u) != 0u) continue;
            const uint32_t idx = cell_idx[c];
            if (idx < cells.size() && !cells.is_empty(idx) && cells.seq_has(idx, seq_id)) {
                if (cells.seq_rm(idx, seq_id) && idx < new_head) {
                    new_head = idx;
                }
            }
        }
        if (new_head != cells.size() && new_head < head) {
            head = new_head;
        }
    }
};

extern "C" __attribute__((visibility("default"))) void qwen_kv_commit_tree16(
    llama_seq_id seq_id, llama_pos base_pos, uint16_t keep_col_mask16) noexcept
{
    g_qwen_tree16.active.store(false, std::memory_order_release);
    std::lock_guard<std::mutex> lk(g_qwen_tree16.mtx);
    for (int i = 0; i < 8; ++i) {
        auto & m = g_qwen_tree16.maps[i];
        if (m.kv != nullptr && m.n_nodes >= 2u && m.seq_id == seq_id &&
            (base_pos < 0 || m.base_pos == base_pos)) {
            GlimmerKvTree16CommitHelper::commit_cells(m.kv, seq_id, m.n_nodes, m.cell_idx, keep_col_mask16);
            m.n_nodes  = 0u;
            m.base_pos = -1;
        }
    }
}
"""
    patched_kv_cpp = vocab_work_dir / "glimmer15_llama_kv_cache.private.cpp"
    patched_kv_cpp.write_text(kv_src_patched + kv_1m_helpers, encoding="utf-8", newline="\n")
    patched_kv_obj = vocab_work_dir / "llama-kv-cache.cpp.o"
    res_kv = subprocess.run(
        [cc_llama_unit_base[0], "-I", str(vocab_work_dir), *cc_llama_unit_base[1:], "-c", str(patched_kv_cpp), "-o", str(patched_kv_obj)],
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=180,
    )
    if res_kv.returncode != 0:
        raise RuntimeError(f"Glimmer 1.5 llama-kv-cache.cpp compile failed ({res_kv.returncode}):\n{res_kv.stderr[-3000:]}")
    orig_kv_extract = vocab_work_dir / "orig-llama-kv-cache.cpp.o"
    res_kv_ext = subprocess.run(
        [str(ar_exe), "p", str(orig_libllama_path), "llama-kv-cache.cpp.o"],
        env=env,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        timeout=60,
    )
    if res_kv_ext.returncode != 0 or not res_kv_ext.stdout:
        raise RuntimeError("Failed to extract baseline llama-kv-cache.cpp.o from libllama.a")
    orig_kv_extract.write_bytes(res_kv_ext.stdout)
    miss_kv = {
        s
        for s in (
            base._defined_external_symbols(nm_exe, orig_kv_extract, env)
            - base._defined_external_symbols(nm_exe, patched_kv_obj, env)
        )
        if not s.startswith("_ZNSt3__1")
    }
    if miss_kv:
        raise RuntimeError(f"Patched llama-kv-cache.cpp.o missing required symbols: {sorted(miss_kv)}")

    # Patch llama-kv-cache-iswa.cpp: decouple 1M logical n_ctx (>131,072) from 16,384 physical GPU kv_base cells
    # (saving +318.5 MiB Direct RAM on Head and +273.0 MiB Direct RAM on Tail while keeping 64K standalone untouched).
    iswa_src_raw = (llama_src / "src/llama-kv-cache-iswa.cpp").read_text(encoding="utf-8")
    iswa_src_patched = base._require_replace(
        iswa_src_raw,
        "    const uint32_t size_base = kv_size;",
        "    const uint32_t size_base = (kv_size > 131072u) ? 16384u : kv_size;",
        "glimmer15_iswa_cap_physical_kv_base_16k_for_1m",
    )
    patched_iswa_cpp = vocab_work_dir / "glimmer15_llama_kv_cache_iswa.private.cpp"
    patched_iswa_cpp.write_text(iswa_src_patched, encoding="utf-8", newline="\n")
    patched_iswa_obj = vocab_work_dir / "llama-kv-cache-iswa.cpp.o"
    res_iswa = subprocess.run(
        [*cc_llama_unit_base, "-c", str(patched_iswa_cpp), "-o", str(patched_iswa_obj)],
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=180,
    )
    if res_iswa.returncode != 0:
        raise RuntimeError(f"Glimmer 1.5 llama-kv-cache-iswa.cpp compile failed ({res_iswa.returncode}):\n{res_iswa.stderr[-3000:]}")
    orig_iswa_extract = vocab_work_dir / "orig-llama-kv-cache-iswa.cpp.o"
    res_iswa_ext = subprocess.run(
        [str(ar_exe), "p", str(orig_libllama_path), "llama-kv-cache-iswa.cpp.o"],
        env=env,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        timeout=60,
    )
    if res_iswa_ext.returncode != 0 or not res_iswa_ext.stdout:
        raise RuntimeError("Failed to extract baseline llama-kv-cache-iswa.cpp.o from libllama.a")
    orig_iswa_extract.write_bytes(res_iswa_ext.stdout)
    miss_iswa = base._defined_external_symbols(nm_exe, orig_iswa_extract, env) - base._defined_external_symbols(
        nm_exe, patched_iswa_obj, env
    )
    if miss_iswa:
        raise RuntimeError(f"Patched llama-kv-cache-iswa.cpp.o missing required symbols: {sorted(miss_iswa)}")

    # Patch src/llama-batch.cpp: allow Path-A-first topological Tree-16 node positions on single seq 0 when qwen_kv_is_tree16_active().
    batch_src_raw = (llama_src / "src/llama-batch.cpp").read_text(encoding="utf-8")
    batch_src_patched = base._require_replace(
        batch_src_raw,
        '#include "llama-batch.h"',
        '#include "llama-batch.h"\nextern "C" bool qwen_kv_is_tree16_active() noexcept;',
        "glimmer15_batch_tree16_extern_decl",
    )
    batch_src_patched = base._require_replace(
        batch_src_patched,
        "                if (pos < cur_seq_pos[seq_id]) {",
        "                if (!qwen_kv_is_tree16_active() && pos < cur_seq_pos[seq_id]) {",
        "glimmer15_batch_allow_tree16_topological_pos",
    )
    patched_batch_cpp = vocab_work_dir / "glimmer15_llama_batch.private.cpp"
    patched_batch_cpp.write_text(batch_src_patched, encoding="utf-8", newline="\n")
    patched_batch_obj = vocab_work_dir / "llama-batch.cpp.o"
    res_batch = subprocess.run(
        [*cc_llama_unit_base, "-c", str(patched_batch_cpp), "-o", str(patched_batch_obj)],
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=180,
    )
    if res_batch.returncode != 0:
        raise RuntimeError(f"Glimmer 1.5 llama-batch.cpp compile failed ({res_batch.returncode}):\n{res_batch.stderr[-3000:]}")
    orig_batch_extract = vocab_work_dir / "orig-llama-batch.cpp.o"
    res_batch_ext = subprocess.run(
        [str(ar_exe), "p", str(orig_libllama_path), "llama-batch.cpp.o"],
        env=env,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        timeout=60,
    )
    if res_batch_ext.returncode != 0 or not res_batch_ext.stdout:
        raise RuntimeError("Failed to extract baseline llama-batch.cpp.o from libllama.a")
    orig_batch_extract.write_bytes(res_batch_ext.stdout)
    miss_batch = base._defined_external_symbols(nm_exe, orig_batch_extract, env) - base._defined_external_symbols(
        nm_exe, patched_batch_obj, env
    )
    if miss_batch:
        raise RuntimeError(f"Patched llama-batch.cpp.o missing required symbols: {sorted(miss_batch)}")

    # Compile patched src/models/muse-glimmer.cpp (final-layer prefill crop) and weaken unity_6_cxx.cxx.o duplicates
    muse_src_patched = _patch_muse_glimmer_final_layer_crop(
        (llama_src / "src/models/muse-glimmer.cpp").read_text(encoding="utf-8")
    )
    patched_muse_cpp = vocab_work_dir / "glimmer15_muse_glimmer.private.cpp"
    patched_muse_cpp.write_text(muse_src_patched, encoding="utf-8", newline="\n")
    glimmer15_muse_model_obj = out_dir / "glimmer15_muse_model.o"
    res_muse = subprocess.run(
        [
            *cc_llama_unit_base,
            "-I",
            str(llama_src / "src/models"),
            "-c",
            str(patched_muse_cpp),
            "-o",
            str(glimmer15_muse_model_obj),
        ],
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=180,
    )
    if res_muse.returncode != 0:
        raise RuntimeError(
            f"Glimmer 1.5 muse-glimmer.cpp compile failed ({res_muse.returncode}):\n{res_muse.stderr[-3000:]}"
        )

    # Compile Muse Glimmer 1.5 scoped llama-model.cpp factory (replaces legacy llama-model-qwen-only.o)
    model_factory_text = (llama_src / "src/llama-model.cpp").read_text(encoding="utf-8")
    mf_start = model_factory_text.index("static llama_model * llama_model_mapping(")
    mf_end = model_factory_text.index("\n}\n", mf_start) + 3
    if "return new llama_model_muse_glimmer(params);" not in model_factory_text[mf_start:mf_end]:
        raise RuntimeError("Upstream llama-model.cpp is missing llama_model_muse_glimmer factory case")
    mf_replacement = (
        "static llama_model * llama_model_mapping(llm_arch arch, const llama_model_params & params) {\n"
        '    if (arch != LLM_ARCH_MUSE_GLIMMER) throw std::runtime_error("This PS5-MuseGlimmer-1.5 title admits only Muse Glimmer");\n'
        "    return new llama_model_muse_glimmer(params);\n"
        "}\n"
    )
    patched_model_factory_cpp = vocab_work_dir / "glimmer15_llama_model_factory.private.cpp"
    patched_model_factory_cpp.write_text(
        model_factory_text[:mf_start] + mf_replacement + model_factory_text[mf_end:],
        encoding="utf-8",
        newline="\n",
    )
    glimmer15_llama_model_factory_obj = out_dir / "glimmer15_llama_model_factory.o"
    res_mf = subprocess.run(
        [
            *cc_llama_unit_base,
            "-I",
            str(llama_src / "src/models"),
            "-ffunction-sections",
            "-fdata-sections",
            "-c",
            str(patched_model_factory_cpp),
            "-o",
            str(glimmer15_llama_model_factory_obj),
        ],
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=240,
    )
    if res_mf.returncode != 0:
        raise RuntimeError(
            f"Glimmer 1.5 llama-model.cpp factory compile failed ({res_mf.returncode}):\n{res_mf.stderr[-3000:]}"
        )
    orig_mf_path = Path(
        next(
            v
            for k, v in remap.items()
            if "1443b5727f753de9-llama-model-qwen-only.o" in v
            or "1443b5727f753de9-llama-model-qwen-only.o" in k
            or "llama-model-qwen-only.o" in k
        )
    )
    miss_mf = base._defined_external_symbols(nm_exe, orig_mf_path, env) - base._defined_external_symbols(
        nm_exe, glimmer15_llama_model_factory_obj, env
    )
    if miss_mf:
        raise RuntimeError(f"Glimmer 1.5 llama-model factory missing required symbols: {sorted(miss_mf)}")

    # Compile bounded CPU small-row GET_ROWS kernel supporting Q8_0/BF16/F32 mapped token_embd.weight rows
    ops_src_text = (llama_src / "ggml/src/ggml-cpu/ops.cpp").read_text(encoding="utf-8")
    ops_header_prefix = (
        "#include <array>\n"
        "#include <algorithm>\n"
        "#include <cstddef>\n"
        '#include "mapped_source_bridge.h"\n'
        'extern "C" bool qwen_app_small_rows(const void*const*,unsigned,std::size_t,void*,void(*)(void*,unsigned,const void*));\n'
    )
    ops_get_rows_anchor = (
        "void ggml_compute_forward_get_rows(\n"
        "        const ggml_compute_params * params,\n"
        "        ggml_tensor * dst) {\n\n"
        "    const ggml_tensor * src0 = dst->src[0];"
    )
    ops_get_rows_replacement = (
        ops_get_rows_anchor
        + "\n"
        + """    if (qwen_app_model_source_range_metadata(src0->data, ggml_nbytes(src0))) {
        if (params->ith != 0) return;
        const auto * ids = dst->src[1];
        GGML_ASSERT((src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_Q8_0) &&
            ids->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_F32);
        GGML_ASSERT(src0->nb[0] == ggml_type_size(src0->type) && dst->nb[0] == 4 &&
            src0->ne[0] == dst->ne[0] && src0->ne[2] == ids->ne[1] && src0->ne[3] == ids->ne[2]);
        GGML_ASSERT(!qwen_app_model_source_range_metadata(ids->data, ggml_nbytes(ids)) &&
            !qwen_app_model_source_range_metadata(dst->data, ggml_nbytes(dst)));
        const size_t bytes = ggml_row_size(src0->type, src0->ne[0]);
        GGML_ASSERT(bytes && bytes <= (1u << 20));
        ggml_to_float_t const to_float_fn = (src0->type == GGML_TYPE_Q8_0) ? ggml_get_type_traits(src0->type)->to_float : nullptr;
        GGML_ASSERT(src0->type != GGML_TYPE_Q8_0 || to_float_fn != nullptr);
        for (int64_t first = 0; first < ggml_nelements(ids); first += 8) {
            const unsigned n = unsigned(std::min<int64_t>(8, ggml_nelements(ids) - first));
            std::array<const void *, 8> keys{};
            std::array<float *, 8> outputs{};
            for (unsigned i = 0; i < n; ++i) {
                const int64_t row = first + i;
                const int64_t z = row / (ids->ne[0] * ids->ne[1]);
                const int64_t y = (row - z * ids->ne[0] * ids->ne[1]) / ids->ne[0];
                const int64_t x = row - z * ids->ne[0] * ids->ne[1] - y * ids->ne[0];
                const int32_t index = *(const int32_t *) ((const char *) ids->data + x*ids->nb[0] + y*ids->nb[1] + z*ids->nb[2]);
                GGML_ASSERT(index >= 0 && index < src0->ne[1]);
                keys[i] = (const char *) src0->data + index*src0->nb[1] + y*src0->nb[2] + z*src0->nb[3];
                outputs[i] = (float *) ((char *) dst->data + x*dst->nb[1] + y*dst->nb[2] + z*dst->nb[3]);
            }
            struct Batch {
                std::array<float *, 8> * outputs;
                ggml_type type;
                int64_t columns;
                std::size_t bytes;
                ggml_to_float_t to_float_fn;
            };
            Batch batch{&outputs, src0->type, src0->ne[0], bytes, to_float_fn};
            const auto consume = [](void * opaque, unsigned i, const void * window) {
                auto & b = *static_cast<Batch *>(opaque);
                if (b.type == GGML_TYPE_Q8_0) b.to_float_fn(window, (*b.outputs)[i], b.columns);
                else if (b.type == GGML_TYPE_BF16) ggml_cpu_bf16_to_fp32(static_cast<const ggml_bf16_t *>(window), (*b.outputs)[i], b.columns);
                else memcpy((*b.outputs)[i], window, b.bytes);
            };
            if (qwen_app_small_rows(keys.data(), n, bytes, &batch, consume)) continue;
            for (unsigned i = 0; i < n; ++i) {
                std::size_t copied = 0;
                const void * window = qwen_app_model_source_chunk(keys[i], bytes, &copied);
                GGML_ASSERT(copied == bytes);
                consume(&batch, i, window);
                qwen_app_model_source_chunk_completed();
            }
        }
        return;
    }"""
    )
    ops_patched_text = (
        ops_header_prefix
        + base._require_replace(ops_src_text, ops_get_rows_anchor, ops_get_rows_replacement, "glimmer15_q8_small_rows_ops")
        + '\nextern "C" bool ggml_app_bounded_cpu_rows_hooks() { return true; }\n'
        + """
extern "C" __attribute__((visibility("default"))) bool glimmer15_read_tok_embd_rows_f32(
    const ggml_tensor * src0, const int32_t * ids, uint32_t n_ids, float * dst_f32) noexcept
{
    if (!src0 || !ids || !dst_f32 || n_ids == 0u || n_ids > 32u || src0->ne[0] != 6656) return false;
    if (src0->type != GGML_TYPE_Q8_0 && src0->type != GGML_TYPE_BF16 && src0->type != GGML_TYPE_F32) return false;
    if (n_ids > 8u) {
        for (uint32_t off = 0u; off < n_ids; off += 8u) {
            const uint32_t chunk = std::min<uint32_t>(8u, n_ids - off);
            if (!glimmer15_read_tok_embd_rows_f32(src0, ids + off, chunk, dst_f32 + size_t(off) * 6656u)) {
                return false;
            }
        }
        return true;
    }
    const size_t bytes = ggml_row_size(src0->type, src0->ne[0]);
    if (bytes == 0u || bytes > (1u << 20)) return false;
    ggml_to_float_t const to_float_fn =
        (src0->type == GGML_TYPE_Q8_0) ? ggml_get_type_traits(src0->type)->to_float : nullptr;
    if (src0->type == GGML_TYPE_Q8_0 && !to_float_fn) return false;

    std::array<const void *, 8> keys{};
    std::array<float *, 8> outputs{};
    for (uint32_t i = 0u; i < n_ids; ++i) {
        const int32_t idx = ids[i];
        if (idx < 0 || int64_t(idx) >= src0->ne[1]) return false;
        keys[i] = static_cast<const char *>(src0->data) + size_t(idx) * src0->nb[1];
        outputs[i] = dst_f32 + size_t(i) * size_t(src0->ne[0]);
    }
    struct EmbBatch {
        std::array<float *, 8> * outputs;
        ggml_type type;
        int64_t columns;
        std::size_t bytes;
        ggml_to_float_t to_float_fn;
    };
    EmbBatch batch{ &outputs, src0->type, src0->ne[0], bytes, to_float_fn };
    const auto consume = [](void * opaque, unsigned i, const void * window) {
        auto & b = *static_cast<EmbBatch *>(opaque);
        if (b.type == GGML_TYPE_Q8_0) b.to_float_fn(window, (*b.outputs)[i], b.columns);
        else if (b.type == GGML_TYPE_BF16) ggml_cpu_bf16_to_fp32(static_cast<const ggml_bf16_t *>(window), (*b.outputs)[i], b.columns);
        else std::memcpy((*b.outputs)[i], window, b.bytes);
    };

    try {
        if (qwen_app_model_source_range_metadata(src0->data, ggml_nbytes(src0))) {
            if (qwen_app_small_rows(keys.data(), n_ids, bytes, &batch, consume)) {
                return true;
            }
            for (uint32_t i = 0u; i < n_ids; ++i) {
                std::size_t copied = 0;
                const void * window = qwen_app_model_source_chunk(keys[i], bytes, &copied);
                if (!window || copied != bytes) return false;
                consume(&batch, i, window);
                qwen_app_model_source_chunk_completed();
            }
            return true;
        }
    } catch (...) {
        return false;
    }
    for (uint32_t i = 0u; i < n_ids; ++i) {
        consume(&batch, i, keys[i]);
    }
    return true;
}
"""
    )
    patched_ops_cpp = vocab_work_dir / "glimmer15_small_rows_ops.private.cpp"
    patched_ops_cpp.write_text(ops_patched_text, encoding="utf-8", newline="\n")
    glimmer15_small_rows_ops_obj = out_dir / "glimmer15_small_rows_ops.o"
    cc_ops = [
        str(llvm_bin / "clang++.exe"),
        "--no-default-config",
        "--target=x86_64-sie-ps5",
        "-DGGML_AVX",
        "-DGGML_AVX2",
        "-DGGML_BMI2",
        "-DGGML_F16C",
        "-DGGML_FMA",
        "-DGGML_SCHED_MAX_COPIES=4",
        "-DGGML_USE_CPU_REPACK",
        "-DGGML_USE_LLAMAFILE",
        "-D_XOPEN_SOURCE=600",
        "-D__BSD_VISIBLE",
        "-fno-stack-protector",
        "-fno-plt",
        "-femulated-tls",
        "-fdenormal-fp-math=ieee",
        "-fvisibility-nodllstorageclass=default",
        "-isysroot",
        str(sdk_root),
        "-nostdinc++",
        "-isystem",
        str(sdk_inc / "c++/v1"),
        "-isystem",
        str(sdk_inc),
        "-std=gnu++17",
        "-fexceptions",
        "-fcxx-exceptions",
        "-frtti",
        "-O3",
        "-DNDEBUG",
        "-fPIC",
        "-mf16c",
        "-mfma",
        "-mbmi2",
        "-mavx",
        "-mavx2",
        "-I",
        str(app_inc),
        "-I",
        str(llama_src / "ggml"),
        "-I",
        str(llama_src / "ggml/src"),
        "-I",
        str(llama_src / "ggml/src/ggml-cpu"),
        "-I",
        str(llama_src / "ggml/include"),
        "-c",
        str(patched_ops_cpp),
        "-o",
        str(glimmer15_small_rows_ops_obj),
    ]
    res_ops = subprocess.run(cc_ops, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=240)
    if res_ops.returncode != 0:
        raise RuntimeError(
            f"Glimmer 1.5 small_rows_ops compile failed ({res_ops.returncode}):\n{res_ops.stderr[-3000:]}"
        )
    orig_ops_path = Path(
        next(
            v
            for k, v in remap.items()
            if "fb5b9d0520cb8e7e-small_rows_ops.o" in v
            or "fb5b9d0520cb8e7e-small_rows_ops.o" in k
            or "small_rows_ops.o" in k
        )
    )
    miss_ops = base._defined_external_symbols(nm_exe, orig_ops_path, env) - base._defined_external_symbols(
        nm_exe, glimmer15_small_rows_ops_obj, env
    )
    if miss_ops:
        raise RuntimeError(f"Glimmer 1.5 small_rows_ops missing required symbols: {sorted(miss_ops)}")

    unity6_extract = vocab_work_dir / "unity_6_cxx.cxx.o"
    res_u6 = subprocess.run(
        [str(ar_exe), "p", str(orig_libllama_path), "unity_6_cxx.cxx.o"],
        env=env,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        timeout=60,
    )
    if res_u6.returncode != 0 or not res_u6.stdout:
        raise RuntimeError("Failed to extract unity_6_cxx.cxx.o from libllama.a")
    unity6_extract.write_bytes(res_u6.stdout)

    nm_u6 = subprocess.run(
        [str(nm_exe), "--defined-only", str(unity6_extract)],
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=60,
    )
    weaken_syms = sorted({
        line.split()[-1]
        for line in nm_u6.stdout.splitlines()
        if "24llama_model_muse_glimmer" in line
    })
    if not weaken_syms:
        raise RuntimeError("Expected llama_model_muse_glimmer symbols in unity_6_cxx.cxx.o")
    weaken_list_file = vocab_work_dir / "weaken_muse_glimmer.syms"
    weaken_list_file.write_text("\n".join(weaken_syms) + "\n", encoding="utf-8", newline="\n")
    res_wk = subprocess.run(
        [str(objcopy), f"--weaken-symbols={weaken_list_file}", str(unity6_extract)],
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=60,
    )
    if res_wk.returncode != 0:
        raise RuntimeError(f"llvm-objcopy --weaken-symbols on unity_6_cxx.cxx.o failed:\n{res_wk.stderr}")

    glimmer_libllama = out_dir / "libllama.glimmer15.a"
    shutil.copy2(orig_libllama_path, glimmer_libllama)
    res_ar = subprocess.run(
        [str(ar_exe), "r", str(glimmer_libllama), str(patched_vocab_obj), str(patched_kv_obj), str(patched_iswa_obj), str(patched_batch_obj), str(unity6_extract)],
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=300,
    )
    if res_ar.returncode != 0:
        raise RuntimeError(f"llvm-ar replacement in libllama.glimmer15.a failed: {res_ar.stderr}")

    # 0e. Glimmer 1.5 llama-context.o (non-overlapping sched/reserve reset + zero-submit UMA readback).
    ctx_src_text = checkpoint_trial_source.transform(
        (llama_src / "src/llama-context.cpp").read_text(encoding="utf-8"), True
    ).replace('#include "checkpoint_device_trial.h"', '#include "checkpoint_device_pool_trial.h"')
    ctx_src_text = base._require_replace(
        ctx_src_text,
        '#include "llama-context.h"',
        '#include "llama-context.h"\n'
        'extern "C" bool qwen_completed_routes_is_active() noexcept;\n'
        'extern "C" bool qwen_app_route_is_decode();\n'
        'namespace {\n'
        'static std::atomic<bool> g_glimmer15_need_full_logits{false};\n'
        'static std::atomic<bool> g_glimmer15_need_q4sk_logits{false};\n'
        'static std::atomic<bool> g_glimmer15_invalidate_gf_prev{false};\n'
        'static thread_local int  g_glimmer15_last_graph_is_decode = -1;\n'
        '} // namespace',
        "glimmer15_ctx_completed_routes_extern_decl",
    )
    ctx_src_text = base._require_replace(
        ctx_src_text,
        "    auto * res = get_gf_res_prev();",
        "    {\n"
        "        const int cur_is_dec = qwen_app_route_is_decode() ? 1 : 0;\n"
        "        const bool phase_flipped = (ubatch.n_tokens <= 16u && g_glimmer15_last_graph_is_decode != cur_is_dec);\n"
        "        if (ubatch.n_tokens <= 16u) {\n"
        "            g_glimmer15_last_graph_is_decode = cur_is_dec;\n"
        "        }\n"
        "        if (g_glimmer15_invalidate_gf_prev.exchange(false, std::memory_order_acq_rel) || phase_flipped) {\n"
        "            for (auto & r_prev : gf_res_prev) {\n"
        "                if (r_prev) r_prev->reset();\n"
        "            }\n"
        "            gf_res_prev_active = nullptr;\n"
        "        }\n"
        "    }\n"
        "    auto * res = get_gf_res_prev();",
        "glimmer15_ctx_invalidate_gf_prev_on_logits_mode_flip",
        count=2,
    )
    ctx_src_text = base._require_replace(
        ctx_src_text,
        "ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft)",
        "qwen_checkpoint_trial::allocate(mbuf_cur,buft)",
        "glimmer15_ctx_pooled_checkpoint_alloc",
    )
    ctx_src_text = base._require_replace(
        ctx_src_text,
        "void llama_context::sched_new(size_t max_nodes, bool parallel) {",
        "void llama_context::sched_new(size_t max_nodes, bool parallel) {\n    sched.reset();",
        "glimmer15_ctx_sched_reset_before_new",
    )
    ctx_src_text = base._require_replace(
        ctx_src_text,
        "    gf_res_reserve.reset(new llm_graph_result(max_nodes));\n    gf_res_prev_active = nullptr;",
        "    gf_res_prev_active = nullptr;\n    gf_res_reserve.reset();\n    gf_res_reserve.reset(new llm_graph_result(max_nodes));",
        "glimmer15_ctx_gf_reserve_reset_before_new",
    )
    ctx_src_text = base._require_replace(
        ctx_src_text,
        "                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));",
        "                if (t_logits->ne[0] < n_vocab && t_logits->ne[1] == n_outputs) {\n"
        "                    const size_t row_bytes = static_cast<size_t>(t_logits->ne[0]) * sizeof(float);\n"
        "                    if (!qwen_completed_routes_is_active()) {\n"
        "                        ggml_backend_tensor_get_2d(\n"
        "                            t_logits, logits_out, 0,\n"
        "                            row_bytes, static_cast<size_t>(n_outputs), row_bytes, static_cast<size_t>(n_vocab) * sizeof(float));\n"
        "                    } else {\n"
        "                        ggml_backend_tensor_get_2d_async(\n"
        "                            backend_res, t_logits, logits_out, 0,\n"
        "                            row_bytes, static_cast<size_t>(n_outputs), row_bytes, static_cast<size_t>(n_vocab) * sizeof(float));\n"
        "                    }\n"
        "                } else if (!qwen_completed_routes_is_active()) {\n"
        "                    ggml_backend_tensor_get(t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));\n"
        "                } else {\n"
        "                    ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));\n"
        "                }",
        "glimmer15_ctx_compact_gpu_argmax_readback",
    )
    patched_ctx_cpp = vocab_work_dir / "glimmer15_llama_context.private.cpp"
    ctx_glimmer_helpers = "\n".join([
        "",
        '#include "llama-kv-cache-iswa.h"',
        'extern "C" void qwen_vk_transpose_tensors_soa4(ggml_backend_t vk_be, ggml_tensor * const * tensors, size_t count) noexcept;',
        'extern "C" __attribute__((visibility("default"))) bool glimmer15_decode_needs_full_logits() noexcept {',
        "    return g_glimmer15_need_full_logits.load(std::memory_order_acquire);",
        "}",
        'extern "C" __attribute__((visibility("default"))) void qwen_context_set_full_logits_mode(llama_context * ctx, bool need_full) noexcept {',
        "    (void)ctx;",
        "    const bool prev = g_glimmer15_need_full_logits.exchange(need_full, std::memory_order_acq_rel);",
        "    if (prev != need_full) {",
        "        g_glimmer15_invalidate_gf_prev.store(true, std::memory_order_release);",
        "    }",
        "}",
        'extern "C" __attribute__((visibility("default"))) bool glimmer15_decode_needs_q4sk_logits() noexcept {',
        "    return g_glimmer15_need_q4sk_logits.load(std::memory_order_acquire);",
        "}",
        'extern "C" __attribute__((visibility("default"))) void qwen_context_set_q4sk_logits_mode(llama_context * ctx, bool need_q4sk) noexcept {',
        "    (void)ctx;",
        "    const bool prev = g_glimmer15_need_q4sk_logits.exchange(need_q4sk, std::memory_order_acq_rel);",
        "    if (prev != need_q4sk) {",
        "        g_glimmer15_invalidate_gf_prev.store(true, std::memory_order_release);",
        "    }",
        "}",
        'extern "C" __attribute__((visibility("default"))) ggml_backend_t qwen_context_get_vk_backend(llama_context * ctx) noexcept {',
        "    if (!ctx) return nullptr;",
        "    ggml_backend_sched_t sched = ctx->get_sched();",
        "    if (!sched) return nullptr;",
        "    const int nb = ggml_backend_sched_get_n_backends(sched);",
        "    for (int i = 0; i < nb; ++i) {",
        "        ggml_backend_t be = ggml_backend_sched_get_backend(sched, i);",
        "        if (!be) continue;",
        "        const char * nm = ggml_backend_name(be);",
        '        if (nm && std::strncmp(nm, "Vulkan", 6) == 0) return be;',
        "    }",
        "    return nullptr;",
        "}",
        'extern "C" __attribute__((visibility("default"))) const ggml_tensor * qwen_context_get_glimmer15_output_tensor(llama_context * ctx) noexcept {',
        "    if (!ctx) return nullptr;",
        "    return ctx->get_model().output;",
        "}",
        'extern "C" __attribute__((visibility("default"))) const ggml_tensor * qwen_context_get_glimmer15_tok_embd_tensor(llama_context * ctx) noexcept {',
        "    if (!ctx) return nullptr;",
        "    return ctx->get_model().tok_embd;",
        "}",
        'extern "C" __attribute__((visibility("default"))) void qwen_context_transpose_glimmer15_soa4(llama_context * ctx) noexcept {',
        "    if (!ctx) return;",
        "    ggml_backend_t vk_be = qwen_context_get_vk_backend(ctx);",
        "    if (!vk_be) return;",
        "    const llama_model & m = ctx->get_model();",
        "    std::vector<ggml_tensor *> tensors;",
        "    tensors.reserve(m.layers.size() * 8u + 4u);",
        "    auto push_q = [&](ggml_tensor * t) {",
        "        if (!t) return;",
        "        if (t->type == GGML_TYPE_IQ2_XS || t->type == GGML_TYPE_IQ2_S ||",
        "            t->type == GGML_TYPE_IQ3_XXS || t->type == GGML_TYPE_IQ4_XS) {",
        "            tensors.push_back(t);",
        "        }",
        "    };",
        "    push_q(m.output);",
        "    for (const auto & ly : m.layers) {",
        "        push_q(ly.wq);",
        "        push_q(ly.wk);",
        "        push_q(ly.wv);",
        "        push_q(ly.wqkv_gate);",
        "        push_q(ly.wo);",
        "        push_q(ly.ffn_gate);",
        "        push_q(ly.ffn_up);",
        "        push_q(ly.ffn_down);",
        "    }",
        "    if (!tensors.empty()) {",
        "        qwen_vk_transpose_tensors_soa4(vk_be, tensors.data(), tensors.size());",
        "    }",
        "}",
        'extern "C" __attribute__((visibility("default"))) size_t qwen_context_swa_seq_get_size(llama_context * ctx, llama_seq_id seq_id) noexcept {',
        "    if (!ctx) return 0;",
        "    if (ctx->get_model().hparams.swa_type == LLAMA_SWA_TYPE_NONE) return 0;",
        "    auto * iswa = static_cast<llama_kv_cache_iswa *>(ctx->get_memory());",
        "    if (!iswa || !iswa->get_swa()) return 0;",
        "    llama_io_write_dummy io(false);",
        "    try {",
        "        iswa->get_swa()->state_write(io, seq_id, 0);",
        "        return io.n_bytes();",
        "    } catch (...) {",
        "        return 0;",
        "    }",
        "}",
        'extern "C" __attribute__((visibility("default"))) size_t qwen_context_swa_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) noexcept {',
        "    if (!ctx || !dst || size == 0) return 0;",
        "    if (ctx->get_model().hparams.swa_type == LLAMA_SWA_TYPE_NONE) return 0;",
        "    auto * iswa = static_cast<llama_kv_cache_iswa *>(ctx->get_memory());",
        "    if (!iswa || !iswa->get_swa()) return 0;",
        "    ctx->synchronize();",
        "    size_t n_written = 0;",
        "    {",
        "        llama_io_write_host io(dst, size);",
        "        try {",
        "            iswa->get_swa()->state_write(io, seq_id, 0);",
        "            n_written = io.n_bytes();",
        "        } catch (...) {",
        "            return 0;",
        "        }",
        "    }",
        "    ctx->synchronize();",
        "    return n_written;",
        "}",
        'extern "C" __attribute__((visibility("default"))) bool qwen_context_swa_seq_restore_and_trim(',
        "    llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_pos trim_from_pos) noexcept {",
        "    if (!ctx || !src || size == 0 || trim_from_pos < 0) return false;",
        "    if (ctx->get_model().hparams.swa_type == LLAMA_SWA_TYPE_NONE) return false;",
        "    auto * iswa = static_cast<llama_kv_cache_iswa *>(ctx->get_memory());",
        "    if (!iswa || !iswa->get_base() || !iswa->get_swa()) return false;",
        "    ctx->synchronize();",
        "    auto * base_kv = iswa->get_base();",
        "    auto * swa_kv  = iswa->get_swa();",
        "    base_kv->seq_rm(seq_id, trim_from_pos, -1);",
        "    swa_kv->clear(true);",
        "    size_t n_read = 0;",
        "    {",
        "        llama_io_read_host io(src, size);",
        "        try {",
        "            swa_kv->state_read(io, seq_id, 0);",
        "            n_read = io.n_bytes();",
        "        } catch (...) {",
        "            io.discard();",
        "            return false;",
        "        }",
        "    }",
        "    ctx->synchronize();",
        "    if (n_read != size) return false;",
        "    swa_kv->seq_rm(seq_id, trim_from_pos, -1);",
        "    return true;",
        "}",
        'extern "C" __attribute__((visibility("default"))) bool qwen_context_iswa_prune_swa_before(',
        "    llama_context * ctx, llama_seq_id seq_id, llama_pos min_keep_pos) noexcept {",
        "    if (!ctx || min_keep_pos <= 0) return false;",
        "    if (ctx->get_model().hparams.swa_type == LLAMA_SWA_TYPE_NONE) return false;",
        "    auto * iswa = static_cast<llama_kv_cache_iswa *>(ctx->get_memory());",
        "    if (!iswa || !iswa->get_swa()) return false;",
        "    return iswa->get_swa()->seq_rm(seq_id, 0, min_keep_pos);",
        "}",
        'extern "C" bool qwen_kv_raw_get_geometry(llama_kv_cache * kv, uint32_t * out_cells, uint32_t * out_layers, uint32_t * out_k_row_b, uint32_t * out_v_row_b) noexcept;',
        'extern "C" int32_t qwen_kv_raw_scan_frames(llama_kv_cache * kv, int32_t * out_pos0, uint8_t * out_cnt) noexcept;',
        'extern "C" bool qwen_kv_raw_read_frame(llama_kv_cache * kv, uint32_t frame_idx, void * dst, size_t nbytes) noexcept;',
        'extern "C" bool qwen_kv_raw_write_frame(llama_kv_cache * kv, uint32_t frame_idx, int32_t logical_pos0, uint32_t n_valid, const void * src, size_t nbytes) noexcept;',
        'extern "C" bool qwen_kv_raw_evict_frame(llama_kv_cache * kv, uint32_t frame_idx, bool set_head_to_frame) noexcept;',
        'extern "C" bool qwen_kv_raw_compact_frontier_tail(llama_kv_cache * kv, uint32_t src_frame, uint32_t n_partial, int32_t logical_pos0) noexcept;',
        'static inline llama_kv_cache * qwen_ctx_unwrap_kv_base(void * vctx) noexcept {',
        "    auto * ctx = static_cast<llama_context *>(vctx);",
        "    if (!ctx || ctx->get_model().hparams.swa_type == LLAMA_SWA_TYPE_NONE) return nullptr;",
        "    auto * iswa = static_cast<llama_kv_cache_iswa *>(ctx->get_memory());",
        "    return iswa ? iswa->get_base() : nullptr;",
        "}",
        'extern "C" __attribute__((visibility("default"))) bool qwen_context_kv_base_get_geometry(',
        "    llama_context * ctx, uint32_t * out_cells, uint32_t * out_layers, uint32_t * out_k_row_b, uint32_t * out_v_row_b) noexcept {",
        "    llama_kv_cache * b = qwen_ctx_unwrap_kv_base(ctx);",
        "    return b ? qwen_kv_raw_get_geometry(b, out_cells, out_layers, out_k_row_b, out_v_row_b) : false;",
        "}",
        'extern "C" __attribute__((visibility("default"))) int32_t qwen_context_kv_base_scan_frames(',
        "    void * vctx, int32_t * out_pos0, uint8_t * out_cnt) noexcept {",
        "    llama_kv_cache * b = qwen_ctx_unwrap_kv_base(vctx);",
        "    return b ? qwen_kv_raw_scan_frames(b, out_pos0, out_cnt) : -1;",
        "}",
        'extern "C" __attribute__((visibility("default"))) bool qwen_context_kv_base_read_frame(',
        "    void * vctx, uint32_t frame_idx, void * dst, size_t nbytes) noexcept {",
        "    auto * ctx = static_cast<llama_context *>(vctx);",
        "    llama_kv_cache * b = qwen_ctx_unwrap_kv_base(vctx);",
        "    if (!ctx || !b) return false;",
        "    ctx->synchronize();",
        "    return qwen_kv_raw_read_frame(b, frame_idx, dst, nbytes);",
        "}",
        'extern "C" __attribute__((visibility("default"))) bool qwen_context_kv_base_write_frame(',
        "    void * vctx, uint32_t frame_idx, int32_t logical_pos0, uint32_t n_valid, const void * src, size_t nbytes) noexcept {",
        "    auto * ctx = static_cast<llama_context *>(vctx);",
        "    llama_kv_cache * b = qwen_ctx_unwrap_kv_base(vctx);",
        "    if (!ctx || !b) return false;",
        "    ctx->synchronize();",
        "    const bool ok = qwen_kv_raw_write_frame(b, frame_idx, logical_pos0, n_valid, src, nbytes);",
        "    ctx->synchronize();",
        "    return ok;",
        "}",
        'extern "C" __attribute__((visibility("default"))) bool qwen_context_kv_base_evict_frame(',
        "    void * vctx, uint32_t frame_idx, bool set_head_to_frame) noexcept {",
        "    llama_kv_cache * b = qwen_ctx_unwrap_kv_base(vctx);",
        "    return b ? qwen_kv_raw_evict_frame(b, frame_idx, set_head_to_frame) : false;",
        "}",
        'extern "C" __attribute__((visibility("default"))) bool qwen_context_kv_base_compact_frontier_tail(',
        "    void * vctx, uint32_t src_frame, uint32_t n_partial, int32_t logical_pos0) noexcept {",
        "    auto * ctx = static_cast<llama_context *>(vctx);",
        "    llama_kv_cache * b = qwen_ctx_unwrap_kv_base(vctx);",
        "    if (!ctx || !b) return false;",
        "    ctx->synchronize();",
        "    const bool ok = qwen_kv_raw_compact_frontier_tail(b, src_frame, n_partial, logical_pos0);",
        "    ctx->synchronize();",
        "    return ok;",
        "}",
        "",
    ])
    patched_ctx_cpp.write_text(ctx_src_text + ctx_glimmer_helpers, encoding="utf-8", newline="\n")
    llama_context_obj = out_dir / "glimmer15_api_context.o"
    res_ctx = subprocess.run(
        [
            *cc_llama_unit_base,
            "-I",
            str(api_overlay),
            "-I",
            str(app_inc),
            "-c",
            str(patched_ctx_cpp),
            "-o",
            str(llama_context_obj),
        ],
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=240,
    )
    if res_ctx.returncode != 0:
        raise RuntimeError(
            f"Glimmer 1.5 llama-context.cpp compile failed ({res_ctx.returncode}):\n{res_ctx.stderr[-3000:]}"
        )
    orig_ctx_path = Path(
        next(
            v
            for k, v in remap.items()
            if "308f364d82dca861-context.o" in v or "308f364d82dca861-context.o" in k
        )
    )
    miss_ctx = base._defined_external_symbols(nm_exe, orig_ctx_path, env) - base._defined_external_symbols(
        nm_exe, llama_context_obj, env
    )
    if miss_ctx:
        raise RuntimeError(f"Glimmer 1.5 llama-context.o missing required symbols: {sorted(miss_ctx)}")

    # 1. Shared route-capture ABI object (no-op on dense 52-layer Muse Glimmer 1.5, preserves linker symbols).
    capture_cpp = app_inc / "completed_expert_routes.cpp"
    capture_obj = out_dir / "glimmer15_api_capture.o"
    cc_cap = base.build_route_capture_compile_command(seb["commands"][1], capture_cpp, capture_obj, app_inc, llama_src)
    cc_cap[1:1] = ["-DGLIMMER15_NATIVE_TITLE=1", "-I", str(ROOT / "native")]
    res_cap = subprocess.run(cc_cap, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=180)
    if res_cap.returncode != 0:
        raise RuntimeError(f"Route-capture compile failed ({res_cap.returncode}):\n{res_cap.stderr[-4000:]}")
    orig_cap_path = Path(
        next(v for k, v in remap.items() if "58b802f609c8221b-capture.o" in v or "58b802f609c8221b-capture.o" in k)
    )
    miss_cap = base._defined_external_symbols(nm_exe, orig_cap_path, env) - base._defined_external_symbols(
        nm_exe, capture_obj, env
    )
    if miss_cap:
        raise RuntimeError(f"Route-capture object missing required symbols: {sorted(miss_cap)}")

    # 2. Retained model_graph.o (preserves libllama symbol link closure).
    p1_model_dir = prov / "P1-model-source-65225"
    p1_providers = json.loads(next(p1_model_dir.glob("canonical-P1-providers*.json")).read_text(encoding="utf-8"))
    p1_post_trunk_src = next((p1_model_dir / "graph").glob("*-qwen4exp.post-trunk.cpp"))
    p1_source_view_json = next((p1_model_dir / "graph").glob("source-view*.json"))
    post_trunk_out = out_dir / "glimmer15_api_qwen4exp.post-trunk.cpp"
    post_trunk_out.write_text(
        base.transform_model_graph_skip_zero_output_head(
            base.transform_model_graph_ple_fusion(p1_post_trunk_src.read_text(encoding="utf-8"))
        ),
        encoding="utf-8",
        newline="\n",
    )
    mg_vfs = base.rewrite_vfs_overlay(
        json.loads(p1_source_view_json.read_text(encoding="utf-8")),
        app_inc,
        p1_model_dir / "graph",
    )
    for root_entry in mg_vfs.get("roots", []):
        if "qwen4exp.post-trunk.cpp" in root_entry.get("name", ""):
            root_entry["external-contents"] = post_trunk_out.resolve().as_posix()
    mg_vfs_out = out_dir / "model-graph-source-view.overlay.json"
    mg_vfs_out.write_text(json.dumps(mg_vfs, indent=2) + "\n", encoding="utf-8")
    model_graph_obj = out_dir / "glimmer15_api_model_graph.o"
    cc_mg = base.build_model_graph_compile_command(
        p1_providers["graph_command"], model_graph_obj, app_inc, api_overlay, mg_vfs_out
    )
    cc_mg[1:1] = ["-DGLIMMER15_NATIVE_TITLE=1", "-I", str(ROOT / "native")]
    res_mg = subprocess.run(cc_mg, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=180)
    if res_mg.returncode != 0:
        raise RuntimeError(f"Model graph compile failed ({res_mg.returncode}):\n{res_mg.stderr[-4000:]}")
    orig_mg_path = Path(
        next(v for k, v in remap.items() if "P1-bd7f0537af692d66-model_graph.o" in v or "P1-bd7f0537af692d66-model_graph.o" in k)
    )
    miss_mg = base._defined_external_symbols(nm_exe, orig_mg_path, env) - base._defined_external_symbols(
        nm_exe, model_graph_obj, env
    )
    if miss_mg:
        raise RuntimeError(f"Model graph object missing required symbols: {sorted(miss_mg)}")

    # 3. PS5 gfx1013 Wave64 compute shaders (38 main including IQ4_XS/IQ3_XXS/IQ2_S/IQ2_XS + rms_norm_eq6656, all < 32 KiB SQC I-cache).
    shader_loc_path = Path(
        next(
            item["path"]
            for item in ret
            if isinstance(item, dict) and Path(item.get("original_path", "")).name == "shader-locations.o"
        )
    )
    ps5_shader_objs = base.build_ps5_compute_shader_objects(
        workspace, llama_src, app_inc, shader_loc_path, out_dir, env
    )
    base.build_ps5_gdn_fused_spv_header(workspace, app_inc, out_dir, env, llama_src)

    # 4. Shared Vulkan buffers & UMA 64 MiB stream-read + 16,384 persistent VkDescriptorSet cache object.
    vk_override = next(
        x
        for x in orig_link_rec["bounded_model_source_overrides"]["objects"]
        if x.get("source") == "ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp"
    )
    vk_buf_base = base.reconstruct_completed_upload_vk_buffers_source(
        llama_src,
        ROOT / "patches/native-model-io/0003-ggml-vulkan-buffers.patch",
        vk_override["actual_source"]["sha256"],
    )
    vk_buffers_cpp_out = out_dir / "glimmer15_api_vulkan_buffers.private.cpp"
    vk_buffers_cpp_out.write_text(
        base.transform_vk_buffers_uma_stream_read(vk_buf_base),
        encoding="utf-8",
        newline="\n",
    )
    (out_dir / "ggml-vulkan-shaders.hpp").write_text("#pragma once\n", encoding="utf-8", newline="\n")
    vk_buffers_obj = out_dir / "glimmer15_api_vulkan_buffers.o"
    cc_vk_buf = base.build_vk_buffers_compile_command(
        vk_override["command"], vk_buffers_cpp_out, vk_buffers_obj, app_inc, api_overlay, out_dir
    )
    cc_vk_buf[1:1] = ["-DGLIMMER15_NATIVE_TITLE=1", "-I", str(ROOT / "native")]
    res_vk_buf = subprocess.run(
        cc_vk_buf, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=180
    )
    if res_vk_buf.returncode != 0:
        raise RuntimeError(f"Vulkan buffers compile failed ({res_vk_buf.returncode}):\n{res_vk_buf.stderr[-4000:]}")
    orig_vk_buf_path = Path(
        next(
            v
            for k, v in remap.items()
            if "c740a85da42629f1-vulkan-completed-upload.o" in v or "c740a85da42629f1-vulkan-completed-upload.o" in k
        )
    )
    miss_vk_buf = base._defined_external_symbols(nm_exe, orig_vk_buf_path, env) - base._defined_external_symbols(
        nm_exe, vk_buffers_obj, env
    )
    if miss_vk_buf:
        raise RuntimeError(f"Vulkan buffers object missing required symbols: {sorted(miss_vk_buf)}")

    # 5. Retained llama-graph.o.
    graph_prov = (
        graph_provenance_dir.resolve()
        if graph_provenance_dir
        else (prov.parent.parent / "performance-20261102/G1-current-graph-64020").resolve()
    )
    graph_rec = json.loads((graph_prov / "result.private.json").read_text(encoding="utf-8"))
    graph_src_bytes = (graph_prov / "graph.private.cpp").read_bytes()
    graph_src_sha = hashlib.sha256(graph_src_bytes).hexdigest()
    if graph_src_sha != graph_rec["source"]["sha256"]:
        raise RuntimeError(
            f"Retained llama-graph source SHA-256 mismatch: expected {graph_rec['source']['sha256']}, got {graph_src_sha}"
        )
    llama_graph_cpp_out = out_dir / "glimmer15_api_llama_graph.private.cpp"
    llama_graph_cpp_out.write_text(
        base.transform_graph_inplace_recurrent_state_view(
            base.transform_graph_single_split_decode_router(graph_src_bytes.decode("utf-8"))
        ),
        encoding="utf-8",
        newline="\n",
    )
    llama_graph_obj = out_dir / "glimmer15_api_graph.o"
    cc_lg = base.build_llama_graph_compile_command(
        graph_rec["command"], llama_graph_cpp_out, llama_graph_obj, app_inc, api_overlay
    )
    cc_lg[1:1] = ["-DGLIMMER15_NATIVE_TITLE=1", "-I", str(ROOT / "native")]
    res_lg = subprocess.run(cc_lg, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=180)
    if res_lg.returncode != 0:
        raise RuntimeError(f"Llama graph compile failed ({res_lg.returncode}):\n{res_lg.stderr[-4000:]}")
    orig_lg_path = Path(
        next(v for k, v in remap.items() if "e8152b929e539b9c-graph.o" in v or "e8152b929e539b9c-graph.o" in k)
    )
    miss_lg = base._defined_external_symbols(nm_exe, orig_lg_path, env) - base._defined_external_symbols(
        nm_exe, llama_graph_obj, env
    )
    if miss_lg:
        raise RuntimeError(f"Llama graph object missing required symbols: {sorted(miss_lg)}")

    # 6. Pinned PS5-Vulkan-Inference (9c4bcc0e..., cumulative-compute-gl2-cache-fastwait) driver overlay.
    driver_archive_override: Path | None = None
    changed_driver_members: list[str] = []
    if (driver_root is None) != (driver_manifest is None):
        raise ValueError("--driver-root and --driver-manifest must be supplied together")
    if driver_archive is not None and driver_root is not None:
        raise ValueError("--driver-archive cannot be combined with --driver-root/--driver-manifest")
    if driver_archive is not None:
        driver_archive_override = driver_archive.resolve()
        if not driver_archive_override.is_file():
            raise FileNotFoundError(f"Driver archive not found: {driver_archive_override}")
    if driver_root is not None and driver_manifest is not None:
        drv_root = driver_root.resolve()
        selected_drv = validate_driver(drv_root, driver_manifest.resolve(), lock_cfg["ps5_vulkan_inference"])
        orig_cold_tables = Path(
            next(
                v
                for k, v in remap.items()
                if "b427b2134d4e447a-libvulkan-cold-tables.a" in v or "b427b2134d4e447a-libvulkan-cold-tables.a" in k
            )
        )
        platform_obj: Path | None = None
        npr_path = prov / "native-platform.receipt.private.json"
        mesa_src_dir = drv_root / "vendor/PS5_Mesa"
        mesa_bld_dir = drv_root / "build/gpu_probe/radv-ps5-windows"
        if npr_path.is_file() and mesa_src_dir.is_dir() and mesa_bld_dir.is_dir():
            npr = json.loads(npr_path.read_text(encoding="utf-8"))
            plat_cmd_raw = npr.get("compile_command") or npr.get("command")
            if plat_cmd_raw:
                platform_obj = out_dir / "radv_ps5_platform_native.o"
                cc_plat = base.build_native_platform_compile_command(
                    plat_cmd_raw,
                    ROOT / "native/driver/radv_ps5_platform_native.c",
                    platform_obj,
                    ROOT / "native/driver",
                    mesa_src_dir,
                )
                res_plat = subprocess.run(
                    cc_plat,
                    cwd=str(mesa_bld_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    stdin=subprocess.DEVNULL,
                    timeout=180,
                )
                if res_plat.returncode != 0:
                    raise RuntimeError(
                        f"Native platform compile failed ({res_plat.returncode}):\n{res_plat.stderr[-4000:]}"
                    )
        driver_archive_override, changed_driver_members = overlay_cold_tables_archive(
            orig_cold_tables,
            Path(selected_drv["archive_path"]),
            selected_drv["changed_members"],
            ar_exe,
            out_dir,
            native_platform_object=platform_obj,
            env=env,
        )

    # 7. Retained cache.o (preserves continuous decode descriptor & symbol closure; 0 MoE slots allocated at runtime).
    cache_prov = (
        cache_provenance_dir.resolve()
        if cache_provenance_dir
        else (prov.parent.parent / "performance-20261102/selected-cache-original-overlay-object-65094").resolve()
    )
    cache_rec = json.loads((cache_prov / "result.private.json").read_text(encoding="utf-8"))
    cache_vfs_rewritten = base.rewrite_vfs_overlay(
        json.loads((cache_prov / "selected-view.private.json").read_text(encoding="utf-8")),
        app_inc,
        cache_prov,
    )
    cache_vfs_out = out_dir / "cache-selected-view.overlay.json"
    cache_vfs_out.write_text(json.dumps(cache_vfs_rewritten, indent=2) + "\n", encoding="utf-8")
    pre_slots_cache_cpp = base.transform_cache_wide_batch_and_hot_prewarm(
        base.transform_cache_zero_submit_moe_sync(
            base.transform_cache_direct_bundle_io(
                base.transform_cache_all_hit_fastpath((cache_prov / "cache.private.cpp").read_text(encoding="utf-8"))
            )
        ),
        max_batch=1024,
    )
    orig_cache_path = Path(
        next(v for k, v in remap.items() if "9ff5e9628df23bea-cache.o" in v or "9ff5e9628df23bea-cache.o" in k)
    )
    orig_cache_syms = base._defined_external_symbols(nm_exe, orig_cache_path, env)

    cand_cpp_text = (p1_dir / "candidate-entry.private.cpp").read_text(encoding="utf-8")
    tail_inc_text = (ROOT / "native/app/qwen_api_tail.inc").read_text(encoding="utf-8")
    native_tool = prov / "ps5-native-tool.exe"
    stub_dir = prov / "import-stubs"

    receipts: list[dict] = []
    for idx, profile_name in enumerate(profiles):
        prof = base.GLIMMER15_PROFILES[profile_name]
        arm = arm_override or str(prof["arm"])

        entry_cpp = out_dir / f"glimmer15_entry_{profile_name}.private.cpp"
        entry_cpp.write_text(
            base.transform_glimmer15_candidate_entry(
                cand_cpp_text,
                tail_inc_text,
                profile_name=profile_name,
                arm_name=arm,
                profile_cache_id=locked_profile_cache_id,
            ),
            encoding="utf-8",
            newline="\n",
        )
        entry_obj = out_dir / f"glimmer15_entry_{profile_name}.o"
        cc_entry = base.build_compile_command(
            seb["commands"][1], entry_cpp, entry_obj, app_inc, api_overlay, llama_src, vfs_out
        )
        cc_entry[1:1] = ["-DGLIMMER15_NATIVE_TITLE=1", "-I", str(ROOT / "native")]
        res_entry = subprocess.run(
            cc_entry, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=180
        )
        if res_entry.returncode != 0:
            raise RuntimeError(
                f"Entry compile failed for {profile_name} ({res_entry.returncode}):\n{res_entry.stderr[-4000:]}"
            )

        cache_cpp = out_dir / f"glimmer15_cache_{profile_name}.private.cpp"
        cache_cpp.write_text(
            base.transform_cache_multigroup_and_continuous_decode(
                base.transform_cache_expanded_moe_slots(
                    pre_slots_cache_cpp, max_active_slots=3968, min_active_slots=2048
                ),
                max_active_slots=3968,
                min_active_slots=2048,
            ),
            encoding="utf-8",
            newline="\n",
        )
        cache_obj = out_dir / f"glimmer15_cache_{profile_name}.o"
        cc_cache = base.build_cache_compile_command(
            cache_rec["command"], cache_cpp, cache_obj, app_inc, api_overlay, cache_vfs_out
        )
        cc_cache[1:1] = ["-DGLIMMER15_NATIVE_TITLE=1", "-I", str(ROOT / "native")]
        res_cache = subprocess.run(
            cc_cache, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=180
        )
        if res_cache.returncode != 0:
            raise RuntimeError(
                f"Cache object compile failed for {profile_name} ({res_cache.returncode}):\n{res_cache.stderr[-4000:]}"
            )
        miss_cache = orig_cache_syms - base._defined_external_symbols(nm_exe, cache_obj, env)
        if miss_cache:
            raise RuntimeError(f"Cache object missing required symbols ({profile_name}): {sorted(miss_cache)}")

        pie_elf = out_dir / f"glimmer15-native-{profile_name}.pie.elf"
        ld = base.build_link_command(
            reb["link_command"],
            entry_obj,
            pie_elf,
            remap,
            owner_obj=owner_object.resolve() if owner_object else glimmer_owner_obj,
            identities_obj=identities_object.resolve() if identities_object else None,
            capture_obj=capture_obj,
            cache_obj=cache_obj,
            model_graph_obj=model_graph_obj,
            driver_archive=driver_archive_override,
            ps5_shader_objects=ps5_shader_objs,
            vk_buffers_obj=vk_buffers_obj,
            llama_graph_obj=llama_graph_obj,
            startup_obj=startup_obj,
            bootstrap_obj=bootstrap_obj,
            shader_session_obj=shader_session_obj,
            shader_assets_obj=shader_assets_obj,
            llama_context_obj=llama_context_obj,
            llama_model_factory_obj=glimmer15_llama_model_factory_obj,
            small_rows_ops_obj=glimmer15_small_rows_ops_obj,
            llama_archive=glimmer_libllama,
            extra_model_objs=[glimmer15_muse_model_obj],
        )
        res_ld = subprocess.run(ld, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=600)
        if res_ld.returncode != 0:
            raise RuntimeError(f"Link failed for {profile_name} ({res_ld.returncode}):\n{res_ld.stderr[-4000:]}")
        pie_raw = pie_elf.read_bytes()
        for req_bytes, req_lbl in (
            (b"inkling2\x00", "inkling2 BPE pre-tokenizer"),
            (b"This PS5-MuseGlimmer-1.5 title admits only Muse Glimmer", "glimmer15 llama-model factory"),
            (b"/app0/glimmer15-runtime/entry-b", "glimmer15 preinit bootstrap journal path"),
            (b"/app0/glimmer15-runtime/shader-storage-", "glimmer15 external shader storage path"),
            (b"ps5-glimmer15-first-generation-v1", "glimmer15 first-generation policy schema"),
            (b"ps5-glimmer15-profile-conversion-v1", "glimmer15 profile conversion receipt schema"),
            (b"MGPXSSD1", "glimmer15 SSD prefix cache magic"),
            (b"<atem:function_calls>", "glimmer15 ATEM tool-calling parser/renderer"),
        ):
            if req_bytes not in pie_raw:
                raise RuntimeError(f"Linked PIE ELF for {profile_name} missing required {req_lbl}")
        if b"This original-precision title admits only Qwen4Exp" in pie_raw:
            raise RuntimeError("Legacy Qwen4Exp-only model factory remained linked in Glimmer 1.5 PIE ELF")
        del pie_raw

        drv_geom = audit_linked_storage(pie_elf, orig_link_rec["lossless_driver_tables"])
        if not drv_geom.get("passed"):
            raise RuntimeError(f"Driver table storage audit failed for {profile_name}: {drv_geom}")

        app_elf = out_dir / f"application-{profile_name}.pie.elf"
        eboot_elf = out_dir / f"eboot-{profile_name}.elf"
        eboot_arm_bin = out_dir / f"eboot-{arm}.bin"
        steps = [
            ("strip", [str(objcopy), "--strip-debug", str(pie_elf), str(app_elf)]),
            (
                "convert",
                [str(native_tool), "link", "--in", str(app_elf), "--out", str(eboot_elf)]
                + [x for stub in base.IMPORT_STUBS for x in ("--stub", str(stub_dir / stub))],
            ),
            ("sign", [str(native_tool), "self", "--sign", "--in", str(eboot_elf), "--out", str(eboot_arm_bin)]),
            ("inspect", [str(native_tool), "self", "--inspect", "--file", str(eboot_arm_bin)]),
        ]
        inspect_stdout = ""
        for step_name, cmd in steps:
            res = subprocess.run(cmd, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60)
            if res.returncode != 0:
                raise RuntimeError(
                    f"SELF step {step_name} failed for {profile_name} ({res.returncode}):\n{res.stderr[-2000:]}"
                )
            if step_name == "inspect":
                inspect_stdout = res.stdout.strip()

        eboot_bytes = eboot_arm_bin.read_bytes()
        sha256 = hashlib.sha256(eboot_bytes).hexdigest()
        if idx == 0:
            shutil.copy2(eboot_arm_bin, out_dir / "eboot.bin")

        res_tensors = (
            392
            if profile_name == "profile_dual_head_iq4xs"
            else (338 if profile_name == "profile_dual_tail_iq4xs" else 730)
        )
        res_bytes = (
            7201718272
            if profile_name == "profile_dual_head_iq4xs"
            else (6886875136 if profile_name == "profile_dual_tail_iq4xs" else 8540197120)
        )
        summary = {
            "schema": "ps5-glimmer15-openai-api-build-receipt-v1",
            "title_id": app_cfg["title_id"],
            "model_id": app_cfg["model_id"],
            "port": app_cfg["port"],
            "profile": profile_name,
            "arm": arm,
            "profile_cache_id": locked_profile_cache_id,
            "gpu_resident_tensors": res_tensors,
            "gpu_resident_bytes": res_bytes,
            "ssd_token_embd_bytes": 1428883456,
            "direct_ram_banks": 5,
            "embd_shard_magic": "MGEMQ801",
            "ssd_prefix_magic": "MGPXSSD1",
            "custom_wave64_compute_shaders": 38,
            "pie_elf_bytes": pie_elf.stat().st_size,
            "eboot_bytes": len(eboot_bytes),
            "eboot_sha256": sha256,
            "eboot_path": str(eboot_arm_bin),
            "self_inspect_ok": bool(inspect_stdout),
            "driver_tables": drv_geom["table_count"],
            "driver_pool_sha256": drv_geom["actual_linked_pool_SHA256"],
            "changed_driver_members": changed_driver_members,
            "PS5_operations": 0,
        }
        (out_dir / f"receipt-{arm}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        receipts.append(summary)

    return receipts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provenance", type=Path, required=True, help="Retained native build provenance directory")
    parser.add_argument("--workspace", type=Path, required=True, help="PS5 toolchain workspace root")
    parser.add_argument("--llama-src", type=Path, required=True, help="Pinned upstream llama.cpp directory")
    parser.add_argument("--out", type=Path, required=True, help="Build output directory outside the Git repository")
    parser.add_argument(
        "--profile",
        choices=("profile_b_resident", "profile_dual_head_iq4xs", "profile_dual_tail_iq4xs"),
        default="profile_b_resident",
        help="Muse Glimmer 1.5 precision/residency profile to build (default: profile_b_resident)",
    )
    parser.add_argument("--app-include", type=Path, default=ROOT / "native/app", help="native/app header directory")
    parser.add_argument("--cache-provenance", type=Path, default=None, help="Optional cache provenance override")
    parser.add_argument("--graph-provenance", type=Path, default=None, help="Optional llama-graph provenance override")
    parser.add_argument("--driver-root", type=Path, default=None, help="Pinned PS5-Vulkan-Inference checkout root")
    parser.add_argument("--driver-manifest", type=Path, default=None, help="Selected driver manifest.private.json")
    parser.add_argument("--driver-archive", type=Path, default=None, help="Optional pre-overlaid driver archive")
    parser.add_argument("--owner-object", type=Path, default=None, help="Optional override owner.o")
    parser.add_argument("--identities-object", type=Path, default=None, help="Optional override identities.o")
    parser.add_argument("--arm", default=None, help="Optional arm identifier override (single profile only)")
    args = parser.parse_args()

    receipts = build_glimmer15_selfs(
        provenance_dir=args.provenance,
        workspace_dir=args.workspace,
        llama_src_dir=args.llama_src,
        out_dir=args.out,
        profiles=[args.profile],
        app_include_dir=args.app_include,
        cache_provenance_dir=args.cache_provenance,
        graph_provenance_dir=args.graph_provenance,
        driver_root=args.driver_root,
        driver_manifest=args.driver_manifest,
        driver_archive=args.driver_archive,
        owner_object=args.owner_object,
        identities_object=args.identities_object,
        arm_override=args.arm,
    )
    for rec in receipts:
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()

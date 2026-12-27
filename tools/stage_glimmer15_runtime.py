#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Stage the isolated PS5-MuseGlimmer-1.5 (Title PPSA99195, :8088) runtime payload layout on the host.

Assembles an external staging directory matching `/app0/` for Title `PPSA99195`:
  <stage-dir>/.ps5-ai-title
  <stage-dir>/sce_sys/param.json
  <stage-dir>/eboot.bin
  <stage-dir>/glimmer15-runtime/app.json
  <stage-dir>/glimmer15-runtime/development.json
  <stage-dir>/glimmer15-runtime/web/{index.html,app.js,style.css}
  <stage-dir>/glimmer15-runtime/stage-receipt.json
and optionally hard-links/copies packed Profile B GGUF splits + model-receipt.json + external shader storage.

Zero PS5 console network connections or deployments occur in this module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import struct
import sys
import zlib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import build_glimmer15_openai_server as g15_builder
import build_openai_api_server as base

PS5_PROSPERO_SELF_MAGIC = bytes.fromhex("5414f5ee")
EXPECTED_SHADER_STORAGE_SHA256 = "b960fd796148d06166fe950eabb800f3959ba4bbdf121431271c3376719d7524"
EXPECTED_SHADER_STORAGE_BYTES = 8258588
EXPECTED_SHADER_REGISTRY_SHA256 = "2364c5b8144f2aa0b601eb06ea447172a8f5086dfb8388d185e8e23d25c51005"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        if src.resolve() == dst.resolve():
            return
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _sanitize_model_receipt(raw_receipt: dict) -> dict:
    """Strip host filesystem paths before staging model-receipt.json for PS5 /app0."""
    clean = dict(raw_receipt)
    for key in ("original_bf16_receipt", "encoders_receipt"):
        if isinstance(clean.get(key), dict):
            sub = dict(clean[key])
            if "path" in sub:
                sub["name"] = Path(str(sub.pop("path"))).name
            clean[key] = sub
    clean_files = []
    for item in clean.get("files", []):
        row = dict(item)
        row["path"] = Path(str(row["path"])).name
        clean_files.append(row)
    clean["files"] = clean_files
    return clean


def _build_glimmer15_param_json() -> dict:
    return {
        "titleId": "PPSA99195",
        "conceptId": "99195",
        "contentId": "IV0000-PPSA99195_00-PS5GLIMMER1530B1",
        "contentVersion": "01.000.000",
        "masterVersion": "01.00",
        "applicationCategoryType": 0,
        "applicationDrmType": "free",
        "contentBadgeType": 1,
        "ageLevel": {"default": 0},
        "attribute": 0,
        "attribute2": 0,
        "attribute3": 0,
        "gameIntent": {
            "permittedIntents": [
                {"intentType": "launchActivity"},
            ]
        },
        "localizedParameters": {
            "defaultLanguage": "en-US",
            "en-US": {"titleName": "PS5 Muse Glimmer 1.5 (30B)"},
            "ja-JP": {"titleName": "PS5 Muse Glimmer 1.5 (30B)"},
        },
        "amm": {
            "multimapVaRangeInGib": 512,
            "pagetableMemorySizeInMib": 256,
            "vaRangeInGib": 512,
        },
        "kernel": {
            "cpuPageTableSize": 268435456,
            "gpuPageTableSize": 268435456,
        },
    }


def _build_live_console_development_policy(
    *,
    eboot_bytes: int,
    eboot_sha256: str,
    model_receipt_bytes: int,
    model_receipt_sha256: str,
    shader_storage_sha256: str,
    shader_storage_bytes: int,
    run_id: str,
) -> dict:
    shader_app0_path = f"/app0/glimmer15-runtime/shader-storage-{shader_storage_sha256}.bin"
    return {
        "phase": "ps5-glimmer15-live-openai-server",
        "title_id": "PPSA99195",
        "port": 8088,
        "console_operations_enabled": True,
        "deployment_enabled": False,
        "console_validation_enabled": True,
        "validation_deployment_enabled": True,
        "allowed_modes": ["headless-openai-server", "first-generation-validation"],
        "native_first_generation_validation": {
            "schema": "ps5-glimmer15-first-generation-v1",
            "original_revision": "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
            "CPU_matrix_fallback_enabled": False,
            "file_backed_model_mmap_enabled": False,
            "candidate_SELF_bytes": eboot_bytes,
            "candidate_SELF_sha256": eboot_sha256,
            "model_receipt_bytes": model_receipt_bytes,
            "model_receipt_sha256": model_receipt_sha256,
            "run_id": run_id,
            "allow_app0_model_device_translation": True,
        },
        "native_shader_storage": {
            "schema": "ps5-qwen-shader-storage-policy-v1",
            "enabled": True,
            "verify_all_original_assets_before_Vulkan": False,
            "model_and_shader_precision_unchanged": True,
            "persistent_caches_enabled": False,
            "shader_count": 1527,
            "original_bytes": 38712204,
            "stored_bytes": shader_storage_bytes,
            "lookup_entries": 382,
            "registry_sha256": EXPECTED_SHADER_REGISTRY_SHA256,
            "external_file": {
                "schema": "ps5-qwen-external-shader-file-policy-v1",
                "path": shader_app0_path,
                "bytes": shader_storage_bytes,
                "sha256": shader_storage_sha256,
                "input_window_bytes": 49152,
                "single_read_only_descriptor": True,
                "new_model_source_window": False,
            },
            "prior_native_CPU": {
                "report_sha256": "e4b465cc6d8249c2df54ff65e24cb2d2a4a4b31678fa0059553a8b37f62eea22",
                "all_original_assets_completed_on_this_boot": True,
                "same_encoded_resources_and_per_use_decoder_in_current_SELF": True,
                "current_module_input_full_SHA256_required": True,
            },
        },
        "native_resident_Direct_tables": {
            "schema": "ps5-qwen-resident-Direct-tables-v1",
            "enabled": True,
            "CPU_Direct_type": 12,
            "virtual_alignment_bytes": 16384,
            "physical_alignment_bytes": 65536,
            "maximum_mapping_bytes": 9486336,
            "original_tables": 673,
            "original_table_bytes": 9471408,
            "same_virtual_addresses": True,
            "exclusive_NOBITS_audits_required": True,
            "all_original_SHA256_and_readonly_protection_required": True,
            "physical_backing_retained_until_ordinary_OS_close": True,
            "automatic_retries": 0,
        },
        "native_resident_postloader_integrity": {
            "schema": "ps5-qwen-postloader-SELF-integrity-v1",
            "enabled": True,
            "full_current_SELF_SHA256_required": True,
            "maximum_read_window_bytes": 1048576,
            "additional_VM_pages": 19,
            "maximum_passes": 1,
            "GPU_before_completion": False,
            "automatic_retries": 0,
            "cache_recovery_assumed_before_measurement": False,
        },
        "native_source_schedule": {
            "schema": "ps5-qwen-file-range-source-policy-v1",
            "enabled": True,
            "maximum_outstanding_reads": 2,
            "source_window_bytes": 8388608,
            "region_bytes": 1073741824,
            "boundary_margin_bytes": 4194304,
            "coalesce_adjacent_original_bytes": True,
            "unchanged_memory_precision_driver_and_cache_policy": True,
            "require_kernel_target_before_metadata": True,
            "startup_integrity_direct": True,
            "require_kernel_target_after_virtual_probe": True,
        },
        "native_prefill": {
            "schema": "ps5-qwen-bounded-prefill-v1",
            "tokens": 32,
            "all_prompt_outputs_requested": True,
            "generated_token_batch_tokens": 1,
        },
        "native_direct_frame_evidence": {
            "schema": "ps5-qwen-direct-frame-evidence-v2",
            "enabled": True,
            "window_bytes": 1048576,
            "exact_original_BMP_bytes": 8294454,
            "deadline_seconds": 8,
            "require_owned_new_file": True,
            "metadata_ABI": "native_descriptor",
            "exclusive_creator_UID": 1,
        },
        "native_resident_OS_reserve": {
            "schema": "ps5-qwen-postload-next-context-v3",
            "enabled": True,
            "activation_after_original_context_and_positive_completion": False,
            "original_GPU_initialization_and_context_floors_unchanged": False,
            "measured_component_screen_pages": 64,
            "component_observations": {
                "Direct_metadata": 17,
                "idle": 2,
                "context_interval": 41,
                "context_margin": 2,
                "selected_rounding": 2,
            },
            "selected_extra_formula": "max(observed_kernel_minimum,observed_OS_reserved_pages)+64",
            "current_boot_OS_reserved_pages": 206,
            "current_boot_kernel_minimum_pages": 898,
            "original_precision_and_full_F32_comparison_required": True,
            "universal_peak_bound_established": False,
            "original_wait_and_retirement_guards": True,
            "automatic_retries": 0,
            "OS_reserve_counter_unchanged": True,
            "kernel_minimum_threshold_preserved": True,
            "original_additive_application_reserve_replaced": True,
            "observed_refused_prefix_free_pages": 1106,
            "observed_refused_C2_free_pages": 1030,
            "selected_post_context_free_pages": 962,
            "original_GPU_initialization_and_model_load_floors_unchanged": True,
            "activation_after_model_and_positive_upload_retirement": True,
            "selected_context_entry_pages": 1005,
            "measured_context_allowance_pages": 43,
            "observed_before_context_refusal_pages": 1162,
            "observed_original_context_entry_pages": 1197,
        },
        "native_resident_context_reuse": {
            "schema": "ps5-qwen-resident-context-reuse-v1",
            "enabled": True,
            "original_contexts": 1,
            "empty_expert_cache_before_independent_request": False,
            "request_state_still_empty": True,
            "original_memory_reset_required": True,
            "preserve_cumulative_counters": True,
            "retain_all_original_bank_allocations": True,
            "GPU_or_ordinary_floor_changes": 0,
            "all_original_precision_and_complete_F32_comparison_required": True,
            "automatic_retries": 0,
        },
        "native_resident_CPU_metadata": {
            "schema": "ps5-qwen-CPU-metadata-21-v1",
            "enabled": True,
            "sampled_Direct_metadata_pages": 17,
            "sampled_idle_pages": 2,
            "selected_extra_pages": 2,
            "selected_CPU_minimum_extra_pages": 21,
            "GPU_floor_unchanged": True,
            "exit_before_original_GPU_price": True,
            "universal_peak_bound_established": False,
            "automatic_retries": 0,
        },
        "native_resident_incremental_tables": {
            "schema": "ps5-qwen-resident-incremental-tables-v1",
            "enabled": True,
            "maximum_new_output_pages": 1,
            "sampled_Direct_metadata_pages": 17,
            "sampled_idle_pages": 2,
            "per_operation_extra_pages": 20,
            "all_original_SHA256_required": True,
            "GPU_before_complete": False,
        },
        "native_resident_main_SELF": {
            "schema": "ps5-qwen-main-SELF-small-window-v1",
            "enabled": True,
            "window_bytes": 65536,
            "sampled_Direct_metadata_pages": 17,
            "sampled_idle_pages": 2,
            "selected_extra_pages": 2,
            "CPU_floor": "kernel_minimum_plus_21",
            "GPU_and_ordinary_floor_unchanged": True,
            "whole_SHA_bound_to_current_launch": True,
            "automatic_retries": 0,
        },
        "native_resident_CPU_table_pricing": {
            "schema": "ps5-qwen-CPU-table-metadata-v1",
            "enabled": True,
            "CPU_base_extra_pages": 21,
            "output_extra_pages": 20,
            "new_scratch_extra_pages": 19,
            "original_GPU_floor_changes": 0,
            "all_original_tables_and_SHA256_required": True,
            "original_readonly_protection_required": True,
            "backing_retained_until_ordinary_OS_close": True,
            "automatic_retries": 0,
        },
        "native_resident_GPU_load_copy": {
            "schema": "ps5-qwen-resident-GPU-load-copy-v1",
            "enabled": True,
            "maximum_staging_bytes": 67108864,
            "fixture_must_pass_before_model": True,
            "original_fence_wait_reset_and_cleanup": True,
            "disabled_after_model_load": True,
            "automatic_retries": 0,
        },
        "native_indexed_vector_fixture": {
            "schema": "ps5-qwen-indexed-fixture-admission-v1",
            "enabled": True,
            "require_non_dyadic_F32": True,
            "post_fixture_kernel_target_pages": 2974,
        },
        "native_bf16_indexed_vector": {
            "schema": "ps5-qwen-BF16-indexed-vector-v1",
            "enabled": True,
            "decode_only": True,
            "maximum_tokens": 1,
            "original_shape_fixture_required": True,
            "weights_BF16": True,
            "activations_F32": True,
            "accumulation_F32": True,
        },
    }


def _generate_glimmer15_icon0_png(width: int = 512, height: int = 512) -> bytes:
    """Generate a distinct cobalt/violet 512x512 24-bit RGB PNG icon for Title PPSA99195."""
    rows = bytearray()
    cx, cy = width * 0.5, height * 0.5
    for y in range(height):
        rows.append(0)  # filter type 0
        ny = (y - cy) / height
        for x in range(width):
            nx = (x - cx) / width
            r2 = nx * nx + ny * ny
            glow = max(0.0, 1.0 - r2 * 2.8)
            ring = 1.0 if 0.10 <= r2 <= 0.135 else 0.0
            r = min(255, int(18 + 110 * glow + 110 * ring))
            g = min(255, int(26 + 150 * glow + 90 * ring))
            b = min(255, int(58 + 190 * glow))
            rows.extend((r, g, b))

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(rows), level=6)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def stage_glimmer15_runtime(
    *,
    stage_dir: Path,
    eboot_path: Path,
    model_dir: Path | None = None,
    shader_storage_path: Path | None = None,
    libc_prx_path: Path | None = None,
    icon0_path: Path | None = None,
    eagle1l_bundle_path: Path | None = None,
    dflash2_bundle_path: Path | None = None,
    context_tokens: int | None = None,
    prefill_tokens: int | None = None,
    pipeline_role: str | None = None,
    pipeline_rpc_port: int | None = None,
    pipeline_peer_host: str | None = None,
    pipeline_peer_port: int | None = None,
    dflash2_enabled: bool | None = None,
    dflash2_block_tokens: int | None = None,
    dflash2_p_min: float | None = None,
    kv_vault_max_mib: int | None = None,
    enable_live_console_policy: bool = False,
    run_id: str | None = None,
) -> dict:
    """Assemble the isolated `/app0/glimmer15-runtime` payload directory outside Git."""
    app_cfg, geom_cfg, lock_cfg = g15_builder.validate_glimmer15_repo_isolation_contracts()

    stage_dir = stage_dir.resolve()
    if ROOT in stage_dir.parents or stage_dir == ROOT:
        raise ValueError("Staging directory must reside outside the Git repository")
    eboot_src = eboot_path.resolve()
    if not eboot_src.is_file():
        raise FileNotFoundError(f"Signed PS5 SELF eboot.bin not found: {eboot_src}")
    with eboot_src.open("rb") as ef:
        eboot_head = ef.read(4)
    if eboot_head != PS5_PROSPERO_SELF_MAGIC:
        raise ValueError(f"Expected Prospero SELF magic 5414f5ee in {eboot_src}, got {eboot_head.hex()}")

    runtime_dir = stage_dir / "glimmer15-runtime"
    sce_sys_dir = stage_dir / "sce_sys"
    web_dst = runtime_dir / "web"
    sce_sys_dir.mkdir(parents=True, exist_ok=True)
    web_dst.mkdir(parents=True, exist_ok=True)

    (stage_dir / ".ps5-ai-title").write_text(
        f"ps5-ai-native-title-v1\n{base.GLIMMER15_TITLE_ID}\n", encoding="utf-8", newline="\n"
    )
    param_json = _build_glimmer15_param_json()
    (sce_sys_dir / "param.json").write_text(json.dumps(param_json, indent=2) + "\n", encoding="utf-8", newline="\n")
    if icon0_path is not None:
        ip = icon0_path.resolve()
        if not ip.is_file():
            raise FileNotFoundError(f"icon0.png not found: {ip}")
        _link_or_copy(ip, sce_sys_dir / "icon0.png")
    else:
        (sce_sys_dir / "icon0.png").write_bytes(_generate_glimmer15_icon0_png())

    staged_libc_prx = False
    if libc_prx_path is not None:
        lp = libc_prx_path.resolve()
        if not lp.is_file():
            raise FileNotFoundError(f"sce_module/libc.prx not found: {lp}")
        sce_mod_dir = stage_dir / "sce_module"
        sce_mod_dir.mkdir(parents=True, exist_ok=True)
        _link_or_copy(lp, sce_mod_dir / "libc.prx")
        staged_libc_prx = True

    eboot_dst = stage_dir / "eboot.bin"
    _link_or_copy(eboot_src, eboot_dst)
    eboot_bytes = eboot_dst.stat().st_size
    eboot_sha = _sha256_file(eboot_dst)

    staged_app_cfg = dict(app_cfg)
    if context_tokens is not None:
        if not (256 <= context_tokens <= 262144):
            raise ValueError("context_tokens must lie in [256, 262144]")
        staged_app_cfg["context_tokens"] = context_tokens
    if prefill_tokens is not None:
        if not (1 <= prefill_tokens <= 512):
            raise ValueError("prefill_tokens must lie in [1, 512]")
        staged_app_cfg["prefill_tokens"] = int(prefill_tokens)
    if pipeline_role is not None:
        if pipeline_role not in ("standalone", "head", "tail", "kv_vault"):
            raise ValueError(f"Invalid pipeline_role: {pipeline_role}")
        staged_app_cfg["pipeline_role"] = pipeline_role
    if pipeline_rpc_port is not None:
        staged_app_cfg["pipeline_rpc_port"] = int(pipeline_rpc_port)
    if pipeline_peer_host is not None:
        staged_app_cfg["pipeline_peer_host"] = str(pipeline_peer_host)
    if pipeline_peer_port is not None:
        staged_app_cfg["pipeline_peer_port"] = int(pipeline_peer_port)
    if dflash2_enabled is not None:
        staged_app_cfg["dflash2_enabled"] = bool(dflash2_enabled)
    if dflash2_block_tokens is not None:
        if not (2 <= dflash2_block_tokens <= 16):
            raise ValueError("dflash2_block_tokens must lie in [2, 16]")
        staged_app_cfg["dflash2_block_tokens"] = int(dflash2_block_tokens)
    if dflash2_p_min is not None:
        staged_app_cfg["dflash2_p_min"] = float(dflash2_p_min)
    if kv_vault_max_mib is not None:
        if not (64 <= kv_vault_max_mib <= 7168):
            raise ValueError("kv_vault_max_mib must lie in [64, 7168]")
        staged_app_cfg["kv_vault_max_mib"] = int(kv_vault_max_mib)

    for asset in ("index.html", "app.js", "style.css"):
        shutil.copy2(ROOT / "web" / asset, web_dst / asset)

    staged_model_files: list[str] = []
    receipt_bytes = 0
    receipt_sha = "0" * 64
    if model_dir is not None:
        mdir = model_dir.resolve()
        src_rec_path = mdir / "model-receipt.json"
        if not src_rec_path.is_file():
            raise FileNotFoundError(f"model-receipt.json missing in {mdir}")
        raw_rec = json.loads(src_rec_path.read_text(encoding="utf-8"))
        if raw_rec.get("schema") != "ps5-glimmer15-profile-conversion-v1":
            raise ValueError(f"Unexpected model receipt schema: {raw_rec.get('schema')}")
        clean_rec = _sanitize_model_receipt(raw_rec)
        dst_mdir = runtime_dir / "model"
        dst_mdir.mkdir(parents=True, exist_ok=True)
        for frow in clean_rec["files"]:
            fname = Path(frow["path"]).name
            src_f = mdir / fname
            if not src_f.is_file():
                raise FileNotFoundError(f"Packed model split missing: {src_f}")
            _link_or_copy(src_f, dst_mdir / fname)
            staged_model_files.append(fname)
        dst_rec = dst_mdir / "model-receipt.json"
        dst_rec.write_text(json.dumps(clean_rec, indent=2) + "\n", encoding="utf-8", newline="\n")
        receipt_bytes = dst_rec.stat().st_size
        receipt_sha = _sha256_file(dst_rec)
        if clean_rec.get("profile"):
            staged_app_cfg["profile"] = str(clean_rec["profile"])

    (runtime_dir / "app.json").write_text(json.dumps(staged_app_cfg, indent=2) + "\n", encoding="utf-8", newline="\n")

    shader_sha = EXPECTED_SHADER_STORAGE_SHA256
    shader_bytes = EXPECTED_SHADER_STORAGE_BYTES
    staged_shader_file: str | None = None
    if shader_storage_path is not None:
        sp = shader_storage_path.resolve()
        if not sp.is_file():
            raise FileNotFoundError(f"External shader storage file not found: {sp}")
        shader_sha = _sha256_file(sp)
        shader_bytes = sp.stat().st_size
        dst_sp = runtime_dir / f"shader-storage-{shader_sha}.bin"
        _link_or_copy(sp, dst_sp)
        staged_shader_file = dst_sp.name

    staged_eagle1l_file: str | None = None
    if eagle1l_bundle_path is not None:
        ep = eagle1l_bundle_path.resolve()
        if not ep.is_file():
            raise FileNotFoundError(f"GlimmerEagle1L bundle file not found: {ep}")
        with ep.open("rb") as ef:
            if ef.read(8) != b"MGEAG1L1":
                raise ValueError(f"Expected MGEAG1L1 magic in {ep}")
        dst_ep = runtime_dir / "glimmer15-eagle1l.bin"
        _link_or_copy(ep, dst_ep)
        staged_eagle1l_file = dst_ep.name

    staged_dflash2_file: str | None = None
    if dflash2_bundle_path is not None:
        dp = dflash2_bundle_path.resolve()
        if not dp.is_file():
            raise FileNotFoundError(f"DFlash-2 bundle file not found: {dp}")
        with dp.open("rb") as df:
            if df.read(8) != b"MGDFL251":
                raise ValueError(f"Expected MGDFL251 magic in {dp}")
        dst_dp = runtime_dir / "glimmer15-dflash2-5l.bin"
        _link_or_copy(dp, dst_dp)
        staged_dflash2_file = dst_dp.name

    if enable_live_console_policy:
        if receipt_bytes <= 0:
            raise ValueError("--enable-live-console-policy requires --model-dir with model-receipt.json")
        eff_run_id = run_id or secrets.token_hex(16)
        dev_policy = _build_live_console_development_policy(
            eboot_bytes=eboot_bytes,
            eboot_sha256=eboot_sha,
            model_receipt_bytes=receipt_bytes,
            model_receipt_sha256=receipt_sha,
            shader_storage_sha256=shader_sha,
            shader_storage_bytes=shader_bytes,
            run_id=eff_run_id,
        )
    else:
        dev_policy = json.loads((ROOT / "config/development.json").read_text(encoding="utf-8"))
    (runtime_dir / "development.json").write_text(
        json.dumps(dev_policy, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    stage_receipt = {
        "schema": "ps5-glimmer15-stage-receipt-v1",
        "title_id": base.GLIMMER15_TITLE_ID,
        "port": base.GLIMMER15_DEFAULT_PORT,
        "model_id": base.GLIMMER15_MODEL_ID,
        "profile": staged_app_cfg.get("profile", "profile_b_resident"),
        "context_tokens": staged_app_cfg.get("context_tokens", 65536),
        "stage_dir": str(stage_dir),
        "eboot_bytes": eboot_bytes,
        "eboot_sha256": eboot_sha,
        "live_console_policy_enabled": enable_live_console_policy,
        "staged_model_files": staged_model_files,
        "staged_shader_storage": staged_shader_file,
        "staged_eagle1l_bundle": staged_eagle1l_file,
        "staged_dflash2_bundle": staged_dflash2_file,
        "pipeline_role": staged_app_cfg.get("pipeline_role", "standalone"),
        "staged_libc_prx": staged_libc_prx,
        "amm_va_range_gib": param_json["amm"]["vaRangeInGib"],
        "gpu_page_table_bytes": param_json["kernel"]["gpuPageTableSize"],
        "PS5_operations": 0,
    }
    (runtime_dir / "stage-receipt.json").write_text(
        json.dumps(stage_receipt, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return stage_receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-dir", type=Path, required=True, help="Output staging root outside Git")
    parser.add_argument("--eboot", type=Path, required=True, help="Signed PS5 eboot.bin SELF path")
    parser.add_argument("--model-dir", type=Path, default=None, help="Optional packed Profile B model directory")
    parser.add_argument("--shader-storage", type=Path, default=None, help="Optional external shader-storage-*.bin")
    parser.add_argument("--libc-prx", type=Path, default=None, help="Optional Prospero sce_module/libc.prx path")
    parser.add_argument("--icon0", type=Path, default=None, help="Optional custom sce_sys/icon0.png path")
    parser.add_argument("--eagle1l-bundle", type=Path, default=None, help="Optional MGEAG1L1 glimmer15-eagle1l.bin path")
    parser.add_argument("--dflash2-bundle", type=Path, default=None, help="Optional MGDFL251 glimmer15-dflash2-5l.bin path")
    parser.add_argument("--context-tokens", type=int, default=None, help="Optional context_tokens override [256..262144]")
    parser.add_argument("--prefill-tokens", type=int, default=None, help="Optional prefill_tokens override [1..512]")
    parser.add_argument("--pipeline-role", choices=("standalone", "head", "tail", "kv_vault"), default=None)
    parser.add_argument("--pipeline-rpc-port", type=int, default=None)
    parser.add_argument("--pipeline-peer-host", default=None)
    parser.add_argument("--pipeline-peer-port", type=int, default=None)
    parser.add_argument("--dflash2-block-tokens", type=int, default=None)
    parser.add_argument("--dflash2-p-min", type=float, default=None)
    parser.add_argument("--kv-vault-max-mib", type=int, default=None)
    parser.add_argument(
        "--enable-live-console-policy",
        action="store_true",
        help="Emit live console qualification policy in staged development.json (outside Git only)",
    )
    parser.add_argument("--run-id", default=None, help="Optional 32-hex run_id for live console policy")
    args = parser.parse_args()

    rec = stage_glimmer15_runtime(
        stage_dir=args.stage_dir,
        eboot_path=args.eboot,
        model_dir=args.model_dir,
        shader_storage_path=args.shader_storage,
        libc_prx_path=args.libc_prx,
        icon0_path=args.icon0,
        eagle1l_bundle_path=args.eagle1l_bundle,
        dflash2_bundle_path=args.dflash2_bundle,
        context_tokens=args.context_tokens,
        prefill_tokens=args.prefill_tokens,
        pipeline_role=args.pipeline_role,
        pipeline_rpc_port=args.pipeline_rpc_port,
        pipeline_peer_host=args.pipeline_peer_host,
        pipeline_peer_port=args.pipeline_peer_port,
        dflash2_block_tokens=args.dflash2_block_tokens,
        dflash2_p_min=args.dflash2_p_min,
        kv_vault_max_mib=args.kv_vault_max_mib,
        enable_live_console_policy=args.enable_live_console_policy,
        run_id=args.run_id,
    )
    print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    main()

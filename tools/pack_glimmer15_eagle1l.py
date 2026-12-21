#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Pack distilled 1-Layer GPU-Resident EAGLE-DFlash Draft Head (`GlimmerEagle1L`)
into a single 256-byte-aligned PS5 Direct-RAM `SOA4` binary bundle (`MGEAG1L1`,
`/app0/glimmer15-runtime/glimmer15-eagle1l.bin`).

Uses upstream `ggml-quants.c` (`tools/glimmer15_host_quantizers.c`) with the
collected activation `imatrix` vectors from Phase 2 HASS distillation, pre-transposes
all 12 quantized weight matrices into PS5 `gfx1013` Wave64 `SOA4` layout, and optionally
exports dequantized weights to verify zero quantization collapse on held-out rollouts.

Zero PS5 console network connections or deployments occur in this module.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import convert_glimmer15 as conv
from glimmer15 import json_write

EAGLE1L_MAGIC = b"MGEAG1L1"
EAGLE1L_VERSION = 1
EAGLE1L_HEADER_BYTES = 4096
EAGLE1L_PAYLOAD_ALIGN = 256
EAGLE1L_FLAG_SOA4 = 1

# Fixed 22-slot canonical table matching GlimmerEagle1LSlot in qwen_vk_fused_hooks.inc:
# (slot_id, tensor_name, default_qtype, ncols, nrows)
EAGLE1L_SLOTS: list[tuple[int, str, str, int, int]] = [
    (0,  "tap_1_norm.weight",                "F32",     6656,  1),
    (1,  "tap_25_norm.weight",               "F32",     6656,  1),
    (2,  "g_norm.weight",                    "F32",     6656,  1),
    (3,  "blk.0.attn_norm.weight",           "F32",     6656,  1),
    (4,  "blk.0.attn_q_norm.weight",         "F32",     128,   1),
    (5,  "blk.0.attn_k_norm.weight",         "F32",     128,   1),
    (6,  "blk.0.post_attention_norm.weight", "F32",     6656,  1),
    (7,  "blk.0.ffn_norm.weight",            "F32",     6656,  1),
    (8,  "blk.0.post_ffw_norm.weight",       "F32",     6656,  1),
    (9,  "output_norm.weight",               "F32",     6656,  1),
    (10, "fc_tap_v.weight",                  "IQ3_XXS", 13312, 1024),
    (11, "fc_tap_u.weight",                  "IQ3_XXS", 1024,  6656),
    (12, "fc_g.weight",                      "IQ3_XXS", 6656,  6656),
    (13, "fc_e.weight",                      "IQ3_XXS", 6656,  6656),
    (14, "blk.0.attn_q.weight",              "IQ3_XXS", 6656,  4096),
    (15, "blk.0.attn_k.weight",              "IQ3_XXS", 6656,  256),
    (16, "blk.0.attn_v.weight",              "IQ3_XXS", 6656,  256),
    (17, "blk.0.attn_gate.weight",           "IQ3_XXS", 6656,  4096),
    (18, "blk.0.attn_output.weight",         "IQ3_XXS", 4096,  6656),
    (19, "blk.0.ffn_gate.weight",            "IQ2_XS",  6656,  10240),
    (20, "blk.0.ffn_up.weight",              "IQ2_XS",  6656,  10240),
    (21, "blk.0.ffn_down.weight",            "IQ2_XS",  10240, 6656),
]

HEADER_PREFIX_FMT = "<8sIIIIIIIIQII32s8s"  # 96 bytes
TENSOR_DESC_FMT = "<IIIIQQ32s"             # 64 bytes


def _read_safetensors_raw(st_path: Path) -> tuple[dict, memoryview, bytes]:
    raw = st_path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"Truncated safetensors file: {st_path}")
    (hdr_len,) = struct.unpack("<Q", raw[:8])
    hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    mv = memoryview(raw)[8 + hdr_len :]
    return hdr, mv, raw


def pack_eagle1l_bundle(
    *,
    safetensors_path: Path,
    out_bin_path: Path,
    encoder_build_dir: Path,
    llama_src_dir: Path,
    fc_ge_qtype: str = "IQ3_XXS",
    dequant_safetensors_out: Path | None = None,
) -> dict:
    if fc_ge_qtype not in ("IQ3_XXS", "IQ2_XS"):
        raise ValueError(f"fc_ge_qtype must be IQ3_XXS or IQ2_XS, got {fc_ge_qtype}")

    enc_rec = conv.compile_encoders(encoder_build_dir, llama_src_dir)
    dll_path = Path(enc_rec["library"]["path"])
    lib = ctypes.CDLL(str(dll_path))

    lib.glimmer15_quantize_bf16_rows.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    lib.glimmer15_quantize_bf16_rows.restype = ctypes.c_size_t

    lib.glimmer15_dequantize_row.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
    ]
    lib.glimmer15_dequantize_row.restype = ctypes.c_int

    lib.glimmer15_transpose_soa4_rows.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
    ]
    lib.glimmer15_transpose_soa4_rows.restype = ctypes.c_int

    hdr, body_mv, _ = _read_safetensors_raw(safetensors_path)

    payload_chunks: list[bytes] = []
    descs_packed: list[bytes] = []
    manifest_tensors: list[dict] = []
    dequant_f32_blobs: dict[str, tuple[list[int], bytes]] = {}
    cur_offset = 0

    for slot_id, name, default_qt, ncols, nrows in EAGLE1L_SLOTS:
        qtype = fc_ge_qtype if name in ("fc_g.weight", "fc_e.weight") else default_qt
        qid = conv.GGML_TYPE_IDS[qtype]
        if name not in hdr:
            raise KeyError(f"Missing required tensor {name!r} in {safetensors_path}")
        info = hdr[name]
        dtype = info["dtype"]
        shape = list(info["shape"])
        beg, end = info["data_offsets"]
        t_bytes = bytes(body_mv[beg:end])

        if qtype == "F32":
            if dtype != "F32" or shape != [ncols]:
                raise ValueError(f"Norm {name} expected F32 [{ncols}], got {dtype} {shape}")
            out_blob = t_bytes
            used_imatrix = False
            if dequant_safetensors_out is not None:
                dequant_f32_blobs[name] = ([ncols], out_blob)
        else:
            if dtype != "BF16" or shape != [nrows, ncols]:
                raise ValueError(f"Matrix {name} expected BF16 [{nrows}, {ncols}], got {dtype} {shape}")
            if (ncols % 512) != 0 or (nrows % 16) != 0:
                raise ValueError(f"Matrix {name} [{nrows}, {ncols}] violates PS5 SOA4 16x512 alignment")

            imat_name = f"{name}.imatrix"
            imat_ptr = ctypes.c_void_p(0)
            imat_buf = None
            used_imatrix = False
            if imat_name in hdr:
                i_info = hdr[imat_name]
                if i_info["dtype"] == "F32" and list(i_info["shape"]) == [ncols]:
                    ibeg, iend = i_info["data_offsets"]
                    imat_raw = bytes(body_mv[ibeg:iend])
                    imat_buf = ctypes.create_string_buffer(imat_raw, len(imat_raw))
                    imat_ptr = ctypes.cast(imat_buf, ctypes.c_void_p)
                    used_imatrix = True

            expected_qbytes = conv.tensor_byte_size([ncols, nrows], qtype)
            src_buf = ctypes.create_string_buffer(t_bytes, len(t_bytes))
            q_raw_buf = (ctypes.c_uint8 * expected_qbytes)()
            soa4_buf = (ctypes.c_uint8 * expected_qbytes)()

            written = lib.glimmer15_quantize_bf16_rows(
                qid,
                ctypes.cast(src_buf, ctypes.c_void_p),
                ctypes.cast(q_raw_buf, ctypes.c_void_p),
                nrows,
                ncols,
                imat_ptr,
            )
            if int(written) != expected_qbytes:
                raise RuntimeError(f"Quantization byte mismatch on {name} ({qtype}): {written} != {expected_qbytes}")

            if dequant_safetensors_out is not None:
                row_qbytes = expected_qbytes // nrows
                deq_f32 = (ctypes.c_float * (nrows * ncols))()
                q_base = ctypes.addressof(q_raw_buf)
                d_base = ctypes.addressof(deq_f32)
                for r in range(nrows):
                    rc = lib.glimmer15_dequantize_row(
                        qid,
                        ctypes.c_void_p(q_base + r * row_qbytes),
                        ctypes.c_void_p(d_base + r * ncols * 4),
                        ncols,
                    )
                    if rc != 0:
                        raise RuntimeError(f"Dequantize check failed on {name} row {r}")
                dequant_f32_blobs[name] = ([nrows, ncols], ctypes.string_at(d_base, nrows * ncols * 4))

            rc_tr = lib.glimmer15_transpose_soa4_rows(
                qid,
                ctypes.cast(q_raw_buf, ctypes.c_void_p),
                ctypes.cast(soa4_buf, ctypes.c_void_p),
                nrows,
                ncols,
            )
            if rc_tr != 0:
                raise RuntimeError(f"SOA4 transpose failed on {name}")
            out_blob = ctypes.string_at(ctypes.addressof(soa4_buf), expected_qbytes)

        nbytes = len(out_blob)
        pad = (EAGLE1L_PAYLOAD_ALIGN - (nbytes % EAGLE1L_PAYLOAD_ALIGN)) % EAGLE1L_PAYLOAD_ALIGN
        name_b = name.encode("ascii")[:31]

        descs_packed.append(
            struct.pack(
                TENSOR_DESC_FMT,
                slot_id,
                qid,
                ncols,
                nrows,
                cur_offset,
                nbytes,
                name_b.ljust(32, b"\x00"),
            )
        )
        manifest_tensors.append({
            "slot_id": slot_id,
            "name": name,
            "qtype": qtype,
            "ggml_type_id": qid,
            "ncols": ncols,
            "nrows": nrows,
            "offset": cur_offset,
            "bytes": nbytes,
            "imatrix_applied": used_imatrix,
        })
        payload_chunks.append(out_blob)
        if pad:
            payload_chunks.append(b"\x00" * pad)
        cur_offset += nbytes + pad

    payload = b"".join(payload_chunks)
    if len(payload) != cur_offset:
        raise RuntimeError("Payload offset accounting mismatch")
    payload_sha = hashlib.sha256(payload).digest()

    hdr_prefix = struct.pack(
        HEADER_PREFIX_FMT,
        EAGLE1L_MAGIC,
        EAGLE1L_VERSION,
        6656,   # d_model
        10240,  # d_ff
        32,     # n_q
        2,      # n_kv
        128,    # head_dim
        1024,   # tap_rank
        1024,   # swa_window
        len(payload),
        len(EAGLE1L_SLOTS),
        EAGLE1L_FLAG_SOA4,
        payload_sha,
        b"\x00" * 8,
    )
    assert len(hdr_prefix) == 96
    full_hdr_raw = hdr_prefix + b"".join(descs_packed)
    assert len(full_hdr_raw) == 96 + 22 * 64
    full_hdr = full_hdr_raw.ljust(EAGLE1L_HEADER_BYTES, b"\x00")

    out_bin_path = out_bin_path.resolve()
    out_bin_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_bin_path.with_suffix(".bin.tmp")
    with tmp_out.open("wb") as f:
        f.write(full_hdr)
        f.write(payload)
    os.replace(tmp_out, out_bin_path)

    file_sha256 = conv.file_sha256(out_bin_path)

    if dequant_safetensors_out is not None:
        _write_f32_safetensors(dequant_safetensors_out, dequant_f32_blobs)

    conv._unload_cdll(lib)
    receipt = {
        "schema": "ps5-glimmer15-eagle1l-bundle-v1",
        "magic": EAGLE1L_MAGIC.decode("ascii"),
        "version": EAGLE1L_VERSION,
        "fc_ge_qtype": fc_ge_qtype,
        "header_bytes": EAGLE1L_HEADER_BYTES,
        "payload_bytes": len(payload),
        "payload_mib": round(len(payload) / (1024 ** 2), 3),
        "payload_sha256": payload_sha.hex(),
        "bundle_bytes": out_bin_path.stat().st_size,
        "bundle_sha256": file_sha256,
        "tensors": manifest_tensors,
        "PS5_operations": 0,
    }
    json_write(out_bin_path.with_suffix(".receipt.json"), receipt)
    return receipt


def _write_f32_safetensors(out_path: Path, blobs: dict[str, tuple[list[int], bytes]]) -> None:
    hdr_obj: dict[str, dict] = {}
    cursor = 0
    ordered_names = sorted(blobs.keys())
    for nm in ordered_names:
        shp, b = blobs[nm]
        hdr_obj[nm] = {"dtype": "F32", "shape": shp, "data_offsets": [cursor, cursor + len(b)]}
        cursor += len(b)
    hdr_bytes = json.dumps(hdr_obj, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for nm in ordered_names:
            f.write(blobs[nm][1])


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack PS5 SOA4 GlimmerEagle1L bundle (MGEAG1L1)")
    ap.add_argument("--safetensors", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--encoder-build-dir", type=Path, required=True)
    ap.add_argument("--llama-src", type=Path, required=True)
    ap.add_argument("--fc-ge-qtype", choices=("IQ3_XXS", "IQ2_XS"), default="IQ3_XXS")
    ap.add_argument("--dequant-out", type=Path, default=None)
    args = ap.parse_args()

    rec = pack_eagle1l_bundle(
        safetensors_path=args.safetensors,
        out_bin_path=args.out,
        encoder_build_dir=args.encoder_build_dir,
        llama_src_dir=args.llama_src,
        fc_ge_qtype=args.fc_ge_qtype,
        dequant_safetensors_out=args.dequant_out,
    )
    print(
        f"[PackEagle1L] Packed {rec['bundle_bytes']:,} B ({rec['payload_mib']:.2f} MiB GPU Direct-RAM payload, "
        f"sha256={rec['bundle_sha256'][:16]}...) -> {args.out}"
    )


if __name__ == "__main__":
    main()

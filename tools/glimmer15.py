#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Acquire and inspect the pinned meta-models/Muse-Glimmer-1.5-30B BF16 checkpoint
and Unsloth calibration imatrix without running inference or touching a PS5 console.

Metadata inspection uses bounded HTTP ranges, verifies root config/tokenizer/ATEM
template assets plus all 12 safetensors shard headers, and confirms exact BF16
tensor spans before any full weight download is requested.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import struct
import threading
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT / "native/glimmer15/dependencies.lock.json").read_text(encoding="utf-8"))
GEOM_ROOT = json.loads((ROOT / "config/glimmer15_geometry.json").read_text(encoding="utf-8"))
GEOM = GEOM_ROOT["target"]
MODEL = LOCK["model"]["repository"]
REVISION = LOCK["model"]["revision"]
BASE = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/"

IMATRIX_REPO = LOCK["model"]["imatrix_source_repository"]
IMATRIX_REVISION = LOCK["model"]["imatrix_source_revision"]
IMATRIX_FILE = GEOM["imatrix_filename"]
IMATRIX_BYTES = int(GEOM["imatrix_bytes"])
IMATRIX_URL = f"https://huggingface.co/{IMATRIX_REPO}/resolve/{IMATRIX_REVISION}/{IMATRIX_FILE}"

MAX_HEADER = 8 * 1024 * 1024
MAX_RANGE = 64 * 1024 * 1024
WIDTH = {"BF16": 2, "F16": 2, "F32": 4, "I64": 8}
_redirect = threading.local()

REQUIRED_METADATA_FILES = (
    "LICENSE",
    "config.json",
    "generation_config.json",
    "chat_template.jinja",
    "model.safetensors.index.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


def atomic_replace(source: Path, destination: Path) -> None:
    """Bound retries to transient Windows file sharing/permission conflicts."""
    for attempt in range(5):
        try:
            os.replace(source, destination)
            return
        except PermissionError as error:
            if os.name != "nt" or getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 4:
                raise
            time.sleep(0.05 * (2 ** attempt))


def json_write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(data, indent=2, ensure_ascii=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    atomic_replace(temporary, path)


@contextmanager
def writer_lease(path: Path):
    """Hold a nonblocking OS lock; process exit releases it without stale-lock deletion."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if not stream.seek(0, os.SEEK_END):
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError("Another host writer owns the Glimmer 1.5 preparation lease") from error
        else:
            import fcntl
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise RuntimeError("Another host writer owns the Glimmer 1.5 preparation lease") from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def safe_name(name: str) -> str:
    p = PurePosixPath(name)
    if p.is_absolute() or len(p.parts) != 1 or name in ("", ".", "..") or "\\" in name or ":" in name:
        raise ValueError(f"Unsafe single-segment model file name: {name!r}")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise ValueError(f"Unsafe characters in model file name: {name!r}")
    return name


def safe_relpath(name: str) -> str:
    if not name or "\\" in name or ":" in name or name.startswith("/") or name.endswith("/"):
        raise ValueError(f"Unsafe relative model file path: {name!r}")
    p = PurePosixPath(name)
    if p.is_absolute() or not (1 <= len(p.parts) <= 3):
        raise ValueError(f"Unsafe relative model file path depth: {name!r}")
    for part in p.parts:
        if part in ("", ".", "..") or not re.fullmatch(r"[A-Za-z0-9_.-]+", part):
            raise ValueError(f"Unsafe path component in model file path: {name!r}")
    return p.as_posix()


class SessionResponse:
    """Keep the bounded reader interface while returning a pooled HTTPS connection."""
    def __init__(self, response):
        self.response = response
        self.status = response.status_code
        self.headers = response.headers

    def geturl(self):
        return self.response.url

    def read(self, maximum: int) -> bytes:
        chunks = bytearray()
        remaining = maximum
        try:
            while remaining > 0:
                piece = self.response.raw.read(min(remaining, 1 << 20), decode_content=False)
                if not piece:
                    break
                chunks.extend(piece)
                remaining -= len(piece)
            return bytes(chunks)
        except Exception as error:
            raise OSError("Bounded Glimmer 1.5 HTTPS read failed: " + type(error).__name__) from None

    def close(self):
        self.response.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def open_request(target: str, headers: dict[str, str]):
    session = getattr(_redirect, "http_session", None)
    if session is None:
        return urllib.request.urlopen(urllib.request.Request(target, headers=headers), timeout=30)
    try:
        response = session.get(target, headers=headers, stream=True, timeout=(10, 30), allow_redirects=True)
    except Exception as error:
        raise OSError("Bounded Glimmer 1.5 HTTPS request failed: " + type(error).__name__) from None
    if response.status_code >= 400:
        status = response.status_code
        response.close()
        raise urllib.error.HTTPError("redacted-glimmer15-range", status, "Bounded Glimmer 1.5 HTTPS status failure", {}, None)
    return SessionResponse(response)


def request(url: str, start: int | None = None, end: int | None = None):
    headers = {"User-Agent": "ps5-glimmer15/1", "Accept-Encoding": "identity"}
    hf_tok = os.environ.get("HF_TOKEN", "").strip()
    if hf_tok and url.startswith("https://huggingface.co/"):
        headers["Authorization"] = f"Bearer {hf_tok}"
    if start is not None:
        headers["Range"] = f"bytes={start}-" + (str(end) if end is not None else "")
    pinned = start is not None and (url.startswith(BASE) or url == IMATRIX_URL)
    cached = getattr(_redirect, "target", None)
    target = cached[1] if pinned and cached and cached[0] == url else url
    try:
        response = open_request(target, headers)
    except urllib.error.HTTPError as error:
        if target == url or error.code not in (401, 403, 404):
            raise
        error.close()
        response = open_request(url, headers)
    if pinned:
        resolved = response.geturl()
        if not resolved.startswith("https://"):
            response.close()
            raise ValueError("Model acquisition requires an HTTPS redirect")
        _redirect.target = (url, resolved)
    return response


def fetch_small(url: str, maximum: int) -> bytes:
    with request(url) as response:
        data = response.read(maximum + 1)
    if len(data) > maximum:
        raise ValueError("Metadata exceeds bounded download size")
    return data


def fetch_range(url: str, start: int, length: int) -> bytes:
    if start < 0 or not (0 < length <= MAX_RANGE):
        raise ValueError("Invalid bounded range")
    end = start + length - 1
    for attempt in range(3):
        with request(url, start, end) as response:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if response.status != 206 or not match or tuple(map(int, match.groups()[:2])) != (start, end):
                raise ValueError("Server did not honor the exact HTTP range")
            data = response.read(length + 1)
        if len(data) == length:
            return data
        _redirect.target = None
        if attempt == 2:
            raise OSError(f"Truncated or oversized HTTP range ({len(data)} != {length})")
        time.sleep(0.1 * (attempt + 1))
    raise OSError("Unreachable range retry exit")


def tensor_header(name: str, file_bytes: int) -> tuple[dict, int, bytes]:
    clean = safe_name(name)
    prefix = fetch_range(BASE + clean, 0, 8)
    (header_bytes,) = struct.unpack("<Q", prefix)
    if not (2 <= header_bytes <= MAX_HEADER) or 8 + header_bytes > file_bytes:
        raise ValueError(f"Invalid safetensors header: {clean}")
    raw = fetch_range(BASE + clean, 8, header_bytes)
    header = json.loads(raw)
    if not isinstance(header, dict):
        raise ValueError("Safetensors header is not an object")
    intervals = []
    for key, value in header.items():
        if key == "__metadata__":
            continue
        dtype, shape, span = value["dtype"], value["shape"], value["data_offsets"]
        if dtype not in WIDTH or not all(type(x) is int and x >= 0 for x in shape):
            raise ValueError(f"Unexpected original tensor format: {key} ({dtype})")
        if len(span) != 2 or any(type(x) is not int for x in span):
            raise ValueError(f"Invalid tensor offset: {key}")
        begin, end = span
        if begin < 0 or end - begin != math.prod(shape) * WIDTH[dtype] or 8 + header_bytes + end > file_bytes:
            raise ValueError(f"Tensor exceeds its original shard: {key}")
        intervals.append((begin, end))
    intervals.sort()
    if any(right[0] != left[1] for left, right in zip(intervals, intervals[1:])):
        raise ValueError(f"Overlapping or discontinuous tensor data: {clean}")
    if intervals and (intervals[0][0] != 0 or intervals[-1][1] + 8 + header_bytes != file_bytes):
        raise ValueError(f"Unindexed shard bytes: {clean}")
    return header, 8 + header_bytes, raw


def verify_glimmer15_config_and_tokenizer(destination: Path) -> None:
    config = json.loads((destination / "config.json").read_text(encoding="utf-8"))
    tc = config.get("text_config", config)
    if (
        config.get("architectures") != GEOM["architectures"]
        or config.get("model_type") != GEOM["model_type"]
        or config.get("quantization_config")
    ):
        raise ValueError("Checkpoint does not match unquantized BF16 MuseGlimmerForConditionalGeneration")
    expected_tuple = (
        GEOM["num_hidden_layers"],
        GEOM["hidden_size"],
        GEOM["intermediate_size"],
        GEOM["vocab_size"],
        GEOM["num_attention_heads"],
        GEOM["num_key_value_heads"],
        GEOM["head_dim"],
        GEOM["sliding_window"],
        bool(GEOM["tie_word_embeddings"]),
    )
    actual_tuple = (
        tc["num_hidden_layers"],
        tc["hidden_size"],
        tc["intermediate_size"],
        tc["vocab_size"],
        tc["num_attention_heads"],
        tc["num_key_value_heads"],
        tc["head_dim"],
        tc["sliding_window"],
        bool(tc.get("tie_word_embeddings", config.get("tie_word_embeddings", False))),
    )
    if actual_tuple != expected_tuple:
        raise ValueError(f"Muse-Glimmer-1.5-30B geometry mismatch: got {actual_tuple}, expected {expected_tuple}")
    if abs(float(tc["qk_scale_factor"]) - float(GEOM["qk_scale_factor"])) > 1e-6:
        raise ValueError(f"Unexpected qk_scale_factor: {tc.get('qk_scale_factor')}")
    if abs(float(tc["final_logit_softcapping"]) - float(GEOM["final_logit_softcapping"])) > 1e-6:
        raise ValueError(f"Unexpected final_logit_softcapping: {tc.get('final_logit_softcapping')}")
    jinja_text = (destination / "chat_template.jinja").read_text(encoding="utf-8")
    for token_lit in ("<|start|>", "<|message|>", "<|eot|>", "<|eom|>", "<atem:function_calls>"):
        if token_lit not in jinja_text:
            raise ValueError(f"Expected ATEM protocol marker {token_lit!r} in chat_template.jinja")


def prepare(cache: Path, jobs: int) -> dict:
    destination = cache / "model"
    destination.mkdir(parents=True, exist_ok=True)
    api = f"https://huggingface.co/api/models/{MODEL}/revision/{REVISION}?blobs=true"
    metadata = json.loads(fetch_small(api, 4 * 1024 * 1024))
    if metadata.get("sha") != REVISION:
        raise ValueError("Model revision changed")
    json_write(cache / "metadata/repository.json", metadata)
    siblings = {safe_relpath(row["rfilename"]): row for row in metadata["siblings"]}

    for rel in REQUIRED_METADATA_FILES:
        clean = safe_relpath(rel)
        if clean not in siblings:
            raise ValueError(f"Required Muse Glimmer 1.5 metadata file absent on Hugging Face: {clean}")
        path = destination / Path(*PurePosixPath(clean).parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        expected = siblings[clean]["size"]
        if expected > 48 * 1024 * 1024:
            raise ValueError(f"Unexpected metadata size: {clean} ({expected} B)")
        data = fetch_small(BASE + clean, expected)
        if len(data) != expected:
            raise ValueError(f"Metadata size mismatch: {clean}")
        sha = siblings[clean].get("lfs", {}).get("sha256")
        if sha and hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"Metadata SHA256 mismatch: {clean}")
        path.write_bytes(data)

    verify_glimmer15_config_and_tokenizer(destination)
    index = json.loads((destination / "model.safetensors.index.json").read_text(encoding="utf-8"))
    names = sorted(set(index["weight_map"].values()))
    if len(names) != 12:
        raise ValueError(f"Expected 12 safetensors shards for Muse-Glimmer-1.5-30B, found {len(names)}")

    tensor_rows, file_rows = {}, []
    header_dir = cache / "metadata/headers"
    header_dir.mkdir(parents=True, exist_ok=True)

    def one(name: str):
        row = siblings[safe_name(name)]
        lfs = row.get("lfs", {})
        if not re.fullmatch(r"[0-9a-f]{64}", lfs.get("sha256", "")):
            raise ValueError(f"Missing original shard SHA256: {name}")
        header_path = header_dir / (name + ".json")
        header, offset, raw = tensor_header(name, row["size"])
        header_path.write_bytes(raw)
        return name, header, offset, {
            "name": name,
            "bytes": row["size"],
            "sha256": lfs["sha256"],
            "data_offset": offset,
            "header_sha256": hashlib.sha256(raw).hexdigest(),
        }

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(one, name) for name in names]
        for number, future in enumerate(as_completed(futures), 1):
            name, header, offset, row = future.result()
            file_rows.append(row)
            for key, value in header.items():
                if key == "__metadata__":
                    continue
                if key in tensor_rows or index["weight_map"].get(key) != name:
                    raise ValueError(f"Index/header disagreement: {key}")
                tensor_rows[key] = dict(value, file=name, file_offset=offset + value["data_offsets"][0])
            if number % 4 == 0 or number == len(names):
                print(f"Checked original Muse-Glimmer-1.5-30B BF16 shard headers: {number}/{len(names)}", flush=True)

    if set(tensor_rows) != set(index["weight_map"]):
        raise ValueError("Original index has missing tensor data")
    dtype_bytes = Counter()
    dtype_elems = Counter()
    text_tensors = 0
    vision_tensors = 0
    for tname, row in tensor_rows.items():
        elems = math.prod(row["shape"])
        dtype_elems[row["dtype"]] += elems
        dtype_bytes[row["dtype"]] += elems * WIDTH[row["dtype"]]
        if tname.startswith(("vision_tower.", "multi_modal_projector.")):
            vision_tensors += 1
        else:
            text_tensors += 1

    if int(sum(dtype_bytes.values())) != int(index["metadata"]["total_size"]):
        raise ValueError("Original tensor byte count differs from model index")

    manifest = {
        "schema": "ps5-glimmer15-original-bf16-v1",
        "repository": MODEL,
        "revision": REVISION,
        "quantization": False,
        "text_tensor_count": text_tensors,
        "excluded_vision_tensor_count": vision_tensors,
        "dtype_bytes": dict(dtype_bytes),
        "dtype_elements": dict(dtype_elems),
        "files": sorted(file_rows, key=lambda x: x["name"]),
        "tensors": dict(sorted(tensor_rows.items())),
        "PS5_operations": 0,
    }
    json_write(cache / "metadata/checkpoint.json", manifest)
    summary = {
        "manifest": str(cache / "metadata/checkpoint.json"),
        "tensors": len(tensor_rows),
        "text_tensors": text_tensors,
        "excluded_vision_tensors": vision_tensors,
        "shards": len(file_rows),
        "dtype_bytes": dict(dtype_bytes),
        "PS5_operations": 0,
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def download_imatrix(cache: Path) -> dict:
    """Download and SHA-256 verify the pinned Unsloth calibration imatrix file."""
    with writer_lease(cache / "imatrix-download.lock.private"):
        api = f"https://huggingface.co/api/models/{IMATRIX_REPO}/revision/{IMATRIX_REVISION}?blobs=true"
        meta = json.loads(fetch_small(api, 4 * 1024 * 1024))
        if meta.get("sha") != IMATRIX_REVISION:
            raise ValueError("Pinned imatrix repository revision changed")
        siblings = {safe_relpath(r["rfilename"]): r for r in meta["siblings"]}
        if IMATRIX_FILE not in siblings:
            raise ValueError(f"Pinned imatrix file {IMATRIX_FILE} absent in {IMATRIX_REPO}")
        row = siblings[IMATRIX_FILE]
        if int(row["size"]) != IMATRIX_BYTES:
            raise ValueError(f"Unexpected imatrix size: {row['size']} != {IMATRIX_BYTES}")
        expected_sha = row.get("lfs", {}).get("sha256", "")
        dest = cache / "imatrix" / IMATRIX_FILE
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.is_file() or dest.stat().st_size != IMATRIX_BYTES:
            raw = fetch_range(IMATRIX_URL, 0, IMATRIX_BYTES)
            tmp = dest.with_name(dest.name + ".tmp")
            tmp.write_bytes(raw)
            atomic_replace(tmp, dest)
        actual_sha = hashlib.sha256(dest.read_bytes()).hexdigest()
        if expected_sha and actual_sha != expected_sha:
            raise ValueError(f"Imatrix SHA-256 mismatch: {actual_sha} != {expected_sha}")
        receipt = {
            "schema": "ps5-glimmer15-imatrix-v1",
            "repository": IMATRIX_REPO,
            "revision": IMATRIX_REVISION,
            "file": IMATRIX_FILE,
            "path": str(dest.resolve()),
            "bytes": IMATRIX_BYTES,
            "sha256": actual_sha,
            "PS5_operations": 0,
        }
        json_write(cache / "metadata/imatrix-receipt.json", receipt)
        print(json.dumps(receipt, indent=2), flush=True)
        return receipt


def download(
    cache: Path,
    jobs: int,
    timeout_seconds: int = 43200,
    *,
    verify_existing: bool = True,
    range_bytes: int = 32 << 20,
    http_client: str = "stdlib",
    text_only: bool = True,
) -> dict:
    if not (1 <= timeout_seconds <= 86400):
        raise ValueError("Invalid host acquisition deadline")
    if range_bytes not in (8 << 20, 16 << 20, 32 << 20, 64 << 20):
        raise ValueError("Invalid bounded download range")
    if http_client not in ("stdlib", "requests", "xet"):
        raise ValueError("Unknown host acquisition client")
    with writer_lease(cache / "model-download.lock.private"):
        return _download(cache, jobs, timeout_seconds, verify_existing, range_bytes, http_client, text_only)


def _download(
    cache: Path,
    jobs: int,
    timeout_seconds: int,
    verify_existing: bool,
    range_bytes: int,
    http_client: str,
    text_only: bool,
) -> dict:
    if http_client == "requests":
        import requests
    elif http_client == "xet":
        hf_cache_root = str((cache / ".hf_cache").resolve())
        os.environ.setdefault("HF_HOME", hf_cache_root)
        os.environ.setdefault("HF_XET_CACHE", str((cache / ".hf_cache/xet").resolve()))
        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
        from huggingface_hub import hf_hub_download

    manifest = json.loads((cache / "metadata/checkpoint.json").read_text(encoding="utf-8"))
    if manifest["revision"] != REVISION or manifest["quantization"]:
        raise ValueError("Checkpoint identity mismatch")
    destination = cache / "model"
    destination.mkdir(parents=True, exist_ok=True)

    text_shards = {
        row["file"]
        for tname, row in manifest["tensors"].items()
        if not tname.startswith(("vision_tower.", "multi_modal_projector."))
    }
    rows = [r for r in manifest["files"] if (not text_only or r["name"] in text_shards)]
    deadline = time.monotonic() + timeout_seconds
    completed = []

    for row in rows:
        name = safe_name(row["name"])
        target = destination / name
        expected_bytes = int(row["bytes"])
        expected_sha = row["sha256"]

        if target.is_file() and target.stat().st_size == expected_bytes:
            if verify_existing:
                h = hashlib.sha256()
                with target.open("rb") as f:
                    while True:
                        blk = f.read(8 << 20)
                        if not blk:
                            break
                        h.update(blk)
                if h.hexdigest() != expected_sha:
                    raise ValueError(f"Existing shard SHA-256 mismatch: {name}")
            completed.append({"name": name, "bytes": expected_bytes, "sha256": expected_sha})
            continue

        if http_client == "xet":
            local_path = Path(
                hf_hub_download(
                    repo_id=MODEL,
                    filename=name,
                    revision=REVISION,
                    local_dir=str(destination),
                )
            )
            if local_path.stat().st_size != expected_bytes:
                raise ValueError(f"Xet downloaded shard size mismatch: {name}")
        else:
            partial = destination / (name + ".partial")
            offset = partial.stat().st_size if partial.is_file() else 0
            if offset > expected_bytes:
                partial.unlink()
                offset = 0
            with ExitStack() as stack:
                if http_client == "requests":
                    sess = stack.enter_context(requests.Session())
                    _redirect.http_session = sess
                try:
                    with partial.open("ab") as out_f:
                        while offset < expected_bytes:
                            if time.monotonic() >= deadline:
                                raise TimeoutError(f"Acquisition deadline exceeded during {name}")
                            chunk_len = min(range_bytes, expected_bytes - offset)
                            piece = fetch_range(BASE + name, offset, chunk_len)
                            out_f.write(piece)
                            out_f.flush()
                            offset += len(piece)
                finally:
                    _redirect.http_session = None
            h = hashlib.sha256()
            with partial.open("rb") as f:
                while True:
                    blk = f.read(8 << 20)
                    if not blk:
                        break
                    h.update(blk)
            if h.hexdigest() != expected_sha:
                raise ValueError(f"Downloaded shard SHA-256 mismatch: {name}")
            atomic_replace(partial, target)
        completed.append({"name": name, "bytes": expected_bytes, "sha256": expected_sha})
        print(f"Acquired verified shard {len(completed)}/{len(rows)}: {name}", flush=True)

    receipt = {
        "schema": "ps5-glimmer15-download-receipt-v1",
        "repository": MODEL,
        "revision": REVISION,
        "text_only": text_only,
        "files": completed,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "PS5_operations": 0,
    }
    json_write(cache / "metadata/download-receipt.json", receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="Inspect pinned metadata and all 12 safetensors shard headers")
    p_prep.add_argument("--cache", type=Path, required=True, help="External model cache directory outside Git")
    p_prep.add_argument("--jobs", type=int, default=4, help="Concurrent bounded range workers")

    p_im = sub.add_parser("download-imatrix", help="Download and verify the pinned Unsloth calibration imatrix")
    p_im.add_argument("--cache", type=Path, required=True, help="External model cache directory outside Git")

    p_dl = sub.add_parser("download", help="Download and SHA-256 verify pinned BF16 safetensors shards")
    p_dl.add_argument("--cache", type=Path, required=True, help="External model cache directory outside Git")
    p_dl.add_argument("--jobs", type=int, default=4, help="Concurrent workers")
    p_dl.add_argument("--timeout-seconds", type=int, default=43200)
    p_dl.add_argument("--no-verify-existing", action="store_true")
    p_dl.add_argument("--range-mib", type=int, choices=(8, 16, 32, 64), default=32)
    p_dl.add_argument("--http-client", choices=("stdlib", "requests", "xet"), default="stdlib")
    p_dl.add_argument("--include-vision-shards", action="store_true")

    args = parser.parse_args()
    cache = args.cache.resolve()
    if ROOT in cache.parents or cache == ROOT:
        raise ValueError("Model cache directory must reside outside the Git repository")

    if args.command == "prepare":
        prepare(cache, max(1, min(16, args.jobs)))
    elif args.command == "download-imatrix":
        download_imatrix(cache)
    elif args.command == "download":
        download(
            cache,
            max(1, min(16, args.jobs)),
            args.timeout_seconds,
            verify_existing=not args.no_verify_existing,
            range_bytes=args.range_mib << 20,
            http_client=args.http_client,
            text_only=not args.include_vision_shards,
        )


if __name__ == "__main__":
    main()

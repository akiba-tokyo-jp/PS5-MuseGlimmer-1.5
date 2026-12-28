# Getting Started

All host verification, model conversion, and cross-build commands run offline or on the host build machine (`PS5_operations = 0`). Keep all build, cache, and model output directories **outside the Git repository**.

## 1. Run Offline Host Verification (`9` Suites, `44` Tests)

```bash
python3 -B -m unittest discover -s tests -v
```

## 2. Acquire `Muse-Glimmer-1.5-30B` Checkpoints

```bash
# Inspect config, ATEM chat template, and safetensors headers
python3 tools/glimmer15.py prepare --cache /path/outside/repo/glimmer15-cache

# Download and SHA-256 verify calibration imatrix (required for Single-PS5 2-bit Profile B)
python3 tools/glimmer15.py download-imatrix --cache /path/outside/repo/glimmer15-cache

# Download and SHA-256 verify BF16 safetensors shards
python3 tools/glimmer15.py download --cache /path/outside/repo/glimmer15-cache --http-client requests
```

## 3. Cross-Build Signed PS5 `eboot.bin` SELF

Both Dual-PS5 (`28L + 24L` Full `IQ4_XS`) and Single-PS5 (`52L` `Profile B`) run from the same unified signed `eboot.bin`:

```bash
python3 tools/build_glimmer15_openai_server.py \
  --provenance /path/to/provenance \
  --workspace /path/to/ps5-ai \
  --llama-src /path/to/llama.cpp-0a1ef309cdbb9f2024f58a38fb4c42352c5db569 \
  --driver-root /path/to/PS5-Vulkan-Inference \
  --driver-manifest /path/to/manifest.private.json \
  --profile profile_b_resident \
  --out /path/outside/repo/glimmer15-build-selfs
```

## 4A. Stage Dual-PS5 Full 4.25-Bit (`IQ4_XS`, `128K` Context — Recommended)

Stage **PS5 #1 (`Head`, first 28 layers)** and **PS5 #2 (`Tail`, last 24 layers + `output.weight` + 5-layer `DFlash-2`)** pointing to each other over your `1GbE` LAN:

```bash
# PS5 #1 (Head: serves OpenAI HTTP/SSE on :8088, connects to Tail RPC on :8089)
python3 tools/stage_glimmer15_runtime.py \
  --stage-dir /path/outside/repo/glimmer15-head-stage \
  --eboot /path/outside/repo/glimmer15-build-selfs/eboot.bin \
  --model-dir /path/outside/repo/glimmer15-dual-head-iq4xs \
  --context-tokens 131072 \
  --pipeline-role head \
  --peer-host <PS5_TAIL_LAN_IP> \
  --rpc-port 8089 \
  --dflash2-block-tokens 4 \
  --dflash2-p-min 0.48

# PS5 #2 (Tail: serves layer-28..51 + 5-layer DFlash-2 RPC on :8089)
python3 tools/stage_glimmer15_runtime.py \
  --stage-dir /path/outside/repo/glimmer15-tail-stage \
  --eboot /path/outside/repo/glimmer15-build-selfs/eboot.bin \
  --model-dir /path/outside/repo/glimmer15-dual-tail-iq4xs \
  --dflash2-bin /path/outside/repo/glimmer15-dflash2-5l.bin \
  --context-tokens 131072 \
  --pipeline-role tail \
  --rpc-port 8089 \
  --dflash2-block-tokens 4 \
  --dflash2-p-min 0.48
```

## 4B. Stage Single-PS5 2-Bit Hybrid (`Profile B`, `64K` Context)

For a single PS5, quantize/pack Profile B with `tools/convert_glimmer15.py` and stage with `--context-tokens 65536`:

```bash
python3 tools/convert_glimmer15.py compile-encoders \
  --llama-src /path/to/llama.cpp-0a1ef309cdbb9f2024f58a38fb4c42352c5db569 \
  --out /path/outside/repo/glimmer15-encoders

python3 tools/convert_glimmer15.py convert-bf16 \
  --cache /path/outside/repo/glimmer15-cache \
  --llama-src /path/to/llama.cpp-0a1ef309cdbb9f2024f58a38fb4c42352c5db569 \
  --out /path/outside/repo/glimmer15-bf16

python3 tools/convert_glimmer15.py pack-profile \
  --source-gguf /path/outside/repo/glimmer15-bf16/muse-glimmer-1.5-30b-bf16*.gguf \
  --llama-src /path/to/llama.cpp-0a1ef309cdbb9f2024f58a38fb4c42352c5db569 \
  --encoders /path/outside/repo/glimmer15-encoders \
  --imatrix /path/outside/repo/glimmer15-cache/imatrix/imatrix_unsloth.gguf_file \
  --out /path/outside/repo/glimmer15-profile-b

python3 tools/stage_glimmer15_runtime.py \
  --stage-dir /path/outside/repo/glimmer15-single-stage \
  --eboot /path/outside/repo/glimmer15-build-selfs/eboot.bin \
  --model-dir /path/outside/repo/glimmer15-profile-b \
  --context-tokens 65536
```

## 5. Connect OpenCode (PC) to `:8088/v1`

Add a provider entry pointing to your PS5 (`<PS5_HEAD_IP>` for Dual-PS5, or `<PS5_IP>` for Single-PS5) in `~/.config/opencode/opencode.jsonc`:

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "model": "ps5-glimmer15/muse-glimmer-1.5-30b",
  "small_model": "ps5-glimmer15/muse-glimmer-1.5-30b",
  "provider": {
    "ps5-glimmer15": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "PS5 Muse Glimmer 1.5 (30B)",
      "options": {
        "baseURL": "http://<PS5_HEAD_IP>:8088/v1",
        "apiKey": "ps5-local",
        "timeout": 600000
      },
      "models": {
        "muse-glimmer-1.5-30b": {
          "name": "Muse Glimmer 1.5 30B (Dual-PS5 128K)",
          "family": "muse-glimmer",
          "reasoning": true,
          "temperature": true,
          "tool_call": true,
          "interleaved": { "field": "reasoning_content" },
          "limit": { "context": 131072, "output": 32768 }
        }
      }
    }
  }
}
```

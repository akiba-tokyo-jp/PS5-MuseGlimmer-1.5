# Getting started

All commands below run offline or on the host build machine (`PS5_operations = 0`).
All build, cache, and model output directories **must reside outside the Git repository**.

## 1. Run offline host verification suites

```bash
python3 -B -m unittest -v \
  tests/test_development_policy.py \
  tests/test_driver_inputs.py \
  tests/test_glimmer15_contracts.py \
  tests/test_glimmer15_phase1.py \
  tests/test_glimmer15_phase2_shaders.py \
  tests/test_glimmer15_phase3_atem_and_cache.py \
  tests/test_glimmer15_phase4_self_and_server.py
```

## 2. Inspect & acquire pinned `Muse-Glimmer-1.5-30B` BF16 shards and Unsloth `imatrix`

```bash
# Inspect config, ATEM chat_template.jinja, and all 12 safetensors shard headers via bounded HTTP ranges
python3 tools/glimmer15.py prepare --cache /path/outside/repo/glimmer15-cache

# Download and SHA-256 verify pinned Unsloth calibration imatrix (13.42 MB)
python3 tools/glimmer15.py download-imatrix --cache /path/outside/repo/glimmer15-cache

# Download and SHA-256 verify text BF16 safetensors shards
python3 tools/glimmer15.py download --cache /path/outside/repo/glimmer15-cache --http-client requests
```

## 3. Audit 5-bank Direct-RAM plan, compile host quantizers, and pack Profile B

```bash
# Audit 731-tensor / 5-bank PS5 Direct-RAM & ISWA Q8_0 KV pricing
python3 tools/convert_glimmer15.py audit-plan --out /path/outside/repo/glimmer15-plan.json

# Compile upstream ggml-quants.c host shared library (Q8_0, IQ4_XS, IQ3_XXS, IQ2_S, imatrix IQ2_XS)
python3 tools/convert_glimmer15.py compile-encoders \
  --llama-src /path/to/llama.cpp-0a1ef309cdbb9f2024f58a38fb4c42352c5db569 \
  --out /path/outside/repo/glimmer15-encoders

# Convert HF BF16 shards to reference BF16 GGUF splits, then quantize/pack standalone Profile B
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
```

## 4. Cross-build signed PS5 `eboot.bin` SELF & stage `/app0/glimmer15-runtime`

```bash
python3 tools/build_glimmer15_openai_server.py \
  --provenance /path/to/provenance \
  --workspace /path/to/ps5-ai \
  --llama-src /path/to/llama.cpp-0a1ef309cdbb9f2024f58a38fb4c42352c5db569 \
  --driver-root /path/to/PS5-Vulkan-Inference \
  --driver-manifest /path/to/manifest.private.json \
  --out /path/outside/repo/glimmer15-build-selfs

python3 tools/stage_glimmer15_runtime.py \
  --stage-dir /path/outside/repo/glimmer15-app0-stage \
  --eboot /path/outside/repo/glimmer15-build-selfs/eboot.bin \
  --model-dir /path/outside/repo/glimmer15-profile-b \
  --context-tokens 32768
```

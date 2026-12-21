# PS5 Muse Glimmer 1.5

**[English](#english) | [日本語](#日本語)**

---

## English

Experimental **Muse-Glimmer-1.5-30B** (`meta-models/Muse-Glimmer-1.5-30B` `@ 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`, Apache-2.0) native inference runtime and standalone headless **OpenAI-compatible HTTP/SSE & ATEM/GBNF Tool-Calling Agent server** targeting a dedicated **PlayStation 5** title (`PPSA99195`, default port `8088`, model ID `muse-glimmer-1.5-30b`, standalone **Profile B `profile_b_resident`**, default **`65,536` (`64K`)** context window, configurable `256 .. 65,536`).

Built directly on the qualified PS5 runtime and static Vulkan/RADV driver assets developed in:

* **[`akiba-tokyo-jp/PS5-Vulkan-Inference`](https://github.com/akiba-tokyo-jp/PS5-Vulkan-Inference)** (`9c4bcc0e56b4473007485488831e12e3cc5ac7d3`, profile `cumulative-compute-gl2-cache-fastwait`, Mesa 26.2.0 `1ba9874f478657ccf6da72ce55f0260164cc0bd0`, dedicated Blake3-isolated `RADV_PS5_PROFILE_CACHE_ID`)
* **[`akiba-tokyo-jp/PS5-Qwen4`](https://github.com/akiba-tokyo-jp/PS5-Qwen4)** (`5e237873a4201d13484e282cd5aff0d0af4ea354`) & **[`akiba-tokyo-jp/PS5-Qwen-Flash-Next`](https://github.com/akiba-tokyo-jp/PS5-Qwen-Flash-Next)** (`33121b844490304ec308f8e9d62b0cdb009335ec`)

Model weights, calibration imatrices, native binaries, SDKs, and private provenance inputs are supplied separately. Committed console execution and deployment flags in [`config/development.json`](config/development.json) remain disabled (`false`), and automated CI / GitHub Actions remain disabled. Start with the [documentation index](docs/README.md), [project status](docs/project-status.md), [architecture](docs/architecture.md), and [getting started guide](docs/getting-started.md).

### Standalone Profile B (`profile_b_resident`) — 100% GDDR6 Resident Trunk Under 10 GiB SSD

Unlike sparse MoE titles that stream cold routed experts from NVMe during token generation, `Muse-Glimmer-1.5-30B` is a **52-layer dense Transformer** (`hidden_size = 6656`, `intermediate_size = 19968`, `vocab_size = 202048`, `32` query heads / `2` KV heads = `16:1` GQA, `head_dim = 128`, sigmoid attention output gate `wqkv_gate`, untied embeddings). **Standalone Profile B** places **all 52 dense layers + `output.weight` (`730` tensors = `7.9537 GiB`) permanently inside PS5 GDDR6 Direct RAM** across **5 suballocated Vulkan banks (`<= 1.987 GiB` each)** while keeping `token_embd.weight` (`Q8_0`, `1.3308 GiB`, `7,072 B/row`) on NVMe backed by a `28.2 MiB` Flexible-RAM `ImmutableRowCache`:

| Component | Tensor Count | Quantization (`imatrix`-guided) | Byte Size (`GiB` / `MiB`) | PS5 Placement |
| --- | :---: | :---: | --- | --- |
| 13 Global Full-Attention blocks (`l = 3, 7, ..., 51`: `q, k, v, gate, out`) | `65` | **`IQ4_XS`** (`4.25 bpw`) | `588,390,400 B` (`561.13 MiB`) | GDDR6 Direct RAM (5 banks) |
| 39 Sliding-Window Attention blocks (`W = 2048`: `q, k, v, gate, out`) | `195` | **`IQ3_XXS`** (`3.0625 bpw`) | `1,678,989,312 B` (`1,601.21 MiB`) | GDDR6 Direct RAM (5 banks) |
| 8 Edge FFN blocks (`l = 0..3, 48..51`: `gate, up` / `down`) | `16` + `8` | **`IQ2_S`** (`2.5625 bpw`) / **`IQ3_XXS`** | `1,089,146,880 B` (`1,038.69 MiB`) | GDDR6 Direct RAM (5 banks) |
| 44 Middle FFN blocks (`l = 4..47`: `gate, up, down`) | `132` | **`IQ2_XS`** (`2.3125 bpw`, Unsloth `imatrix`) | `5,071,233,024 B` (`4,836.31 MiB`) | GDDR6 Direct RAM (5 banks) |
| `output.weight` (`[6656, 202048]`, largest single tensor) | `1` | **`IQ3_XXS`** (`< 1.987 GiB` single-BO cap) | `514,818,304 B` (`490.97 MiB`) | GDDR6 Direct RAM (Bank 4) |
| RMSNorm & synthesized QK-norm weights (`+ 1.0` & `qk_scale = 3.87`) | `313` | **`F32`** | `5,617,664 B` (`5.36 MiB`) | GDDR6 Direct RAM |
| **Total GPU Resident Trunk (`0 B/token` runtime NVMe weight reads)** | **`730`** | Asymmetric `IQ4_XS` / `IQ3_XXS` / `IQ2_S` / `IQ2_XS` / `F32` | **`8,540,197,120 B` (`7.9537 GiB`)** | **5 Direct-RAM Banks (`< 8.15 GiB` ceiling)** |
| `token_embd.weight` (`[6656, 202048]`, `7,072 B/row`) | `1` | **`Q8_0`** (`"MGEMQ801"`) | **`1,428,883,456 B` (`1.3308 GiB`)** | **NVMe `O_DIRECT` + `28.2 MiB` Flexible `ImmutableRowCache`** |
| **Total Model Package Footprint (`731` tensors)** | **`731`** | Standalone Profile B | **`9,969,080,576 B` (`9.2844 GiB`)** | **`~9.8–10.0 GiB` total `/app0` footprint** |

### Key PS5 `gfx1013` & Autonomous-Agent Engineering Features

1. **53 Custom Wave64 Fused Decode/Prefill/Eagle Shaders + `16 KiB` Pre-Decoded GPU `IQ2/IQ3` LUT Buffer + In-Place `SOA4` GDDR6 Weight Tile Layout + 38 Base `gfx1013` Compute Shaders (All `5.1–23.9 KiB <= 32 KiB` SQC I-Cache)**:
   * **Zero-VRAM In-Place `SOA4` Weight Transposer (`qwen_vk_transpose_tensors_soa4`) & Persistent `16 KiB` GPU `LutBuf4` (`g_qwen_glim_iq_lut_buf`)**: Multi-threaded AVX2 `VMOVNTDQA` (`qwen_wc_stream_copy_span`) startup pass transposes all `417` resident quantized matrices (`8,534,579,456 B` = `7.9485 GiB` across `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ4_XS`) in-place inside GDDR6 into 16B-aligned `4 rows x 2 superblocks` (`4 x 512`) `SOA4` Wave64 tiles in **`597.5 ms` (`14.28 GiB/s`)** with `0 B` extra VRAM, while a persistent `16 KiB` L0/GL2-resident pre-decoded `IQ2_XS`/`IQ2_S`/`IQ3_XXS` LUT buffer eliminates embedded `OpConstantComposite` tables, `decode_iq2_code16` ALU loops, and `ps5_glim_gemm_soa.comp` LDS LUT barriers (`-10..12 KiB` SPIR-V per shader -> `5.1–23.9 KiB`).
   * **`ps5_glim_qkvg.comp`, `ps5_glim_ffn_gu.comp`, & `ps5_glim_mmv.comp` (`HAS_GATE` `wog`) Across `_c1` / `_c2` / `_c3` / `_c5`**: 4-Wave64 (`256`-thread, `16`-row/WG) `SOA4`-coalesced fused `attn_q + attn_k + attn_v + wqkv_gate` (`8,704` rows), `ffn_gate + ffn_up + SwiGLU` (`19,968` rows, freeing `+78.7 MiB` Direct RAM, packing `IQ2_S` signs into `gqs_arr`/`uqs_arr` bits `16..23` to save `8` VGPRs), and `wo` (compile-time `#if defined(HAS_GATE)` fused `sigmoid(gate) * attn_out`) / `ffn_down` / `output.weight` across `_c1`, dedicated narrow `_c2` (`MAX_COLS=2`) and `_c3` (`MAX_COLS=3`) Eagle verification pipelines, and single-pass direct-VGPR unrolled `_c5` (`84.26 ms/pass` = `58.80 tok/s` peak 5-column throughput; `12.4–23.6 KiB` SPIR-V).
   * **1-Layer GPU-Resident HASS-Distilled `GlimmerEagle1L` Draft Head (`"MGEAG1L1"`, `127.49 MiB` `SOA4` Payload, `1.15–1.27 ms/step`)**: Optional single-layer Eagle-DFlash hybrid draft head (`d_model = 6656`, `d_ff = 10240`, `32Q / 2KV` `16:1` GQA `head_dim = 128`, sigmoid `attn_gate`, rank-`1024` `[Layer 1, Layer 25]` multi-depth tap adapter, generation-tagged immutable `SWA-1024` `FP16` KV ring `ps5_glim_eagle_swa.comp`, dedicated persistent `VkCommandPool` / `vk_context` eliminating per-step temporary-context heap churn, `132.88 MiB` total Direct RAM gated by `>= 1,024 MiB` post-allocation Direct-RAM floor) sharing target `output.weight` via a fused 4-Wave64 indexed shortlist LM head + 0-ULP `Q4AM` Top-2 Argmax+Margin kernel (`ps5_glim_eagle_lmh_sl.comp`, `8,192` static + dynamic session `row4_group`s = `79.6–99.5 MiB` vs `490.5 MiB`), achieving `48.60%–50.62%` novel-token acceptance (`67.51%–77.97%` combined hybrid Suffix+Eagle acceptance) and lifting sustained English `640`-tok decode to **`24.91 tok/s`**, Japanese SSE to **`29.83–30.37 tok/s`** (`27.13 tok/s` Turn 2), `21.5K`-token OpenCode decode to **`25.88 tok/s` (`+23.2%`)**, ATEM `to=self` reasoning to **`27.38–27.66 tok/s`**, and GBNF tool calls to **`30.04–30.43 tok/s`**.
   * **Stage A Norm/RoPE/Fence Fusions (`ps5_glim_pnp.comp`, `ps5_glim_qknorm_rope.comp`, Coalesced Fence Wait), Occupancy-Tuned Dual-Tile (`64x32` + `128x128`) `SOA4` GEMM (`ps5_glim_gemm_soa.comp`), Unsplit `n_ubatch = 512` Prefill (`1024`-Node Post-Kickoff Submit Coalescing), & L1/L2-Cached `kq_mask` Staging (`0` Write-Combined GPU Reads)**: 8-Wave64 3-way fused `Post-RMSNorm * w1 + Residual Add + Next Pre-RMSNorm * w2` (`11.0 KiB`, `104` dispatches/step replacing `313` ops), 1-Wave64 zero-barrier fused `Q(32h)+K(2h)` QK-RMSNorm + `LLAMA_ROPE_TYPE_NORM` RoPE (`5.1 KiB`), single-syscall coalesced `waitForFences`, 2-Wave64 unrolled `BM=64 x BN=32 x BK=32` (`N = 6..96`, `3` Waves/SIMD, `19.1–23.9 KiB`) + `BM=128 x BN=128 x BK=32` (`N >= 97`, `<= 103` VGPRs = `2` Waves/SIMD, `17.7–18.1 KiB`) `v_pk_fma_f16` `SOA4` prefill GEMMs eliminating `~253.5 MiB` `prealloc_x` scratch, unsplit `n_ubatch = 512` arbitrary-length (`N % 32 != 0`) `<= 32`-token `flash_attn` sub-chunking with post-kickoff `max_nodes_per_submit = 1024` coalescing (`vk_node_cap_splits: 96 -> 48`, `-50%`), and L1/L2-cached `set_input_kq_mask` row staging eliminating 100% of uncached `Vulkan_Host` Write-Combined reads across `16K–64K` prefill and multi-column decode (`21.5K` OpenCode decode **`21.00 -> 25.88 tok/s`, `+23.2%`**).
2. **Stage C Asymmetric 3:1 ISWA (`39` SWA `W = 2048` + `13` Global NoPE) `K = Q8_0 / V = Q4_0` Flash-Attention KV Cache (`377.61 MiB` at `64K`, `-116.19 MiB` Freed)**:
   * `16:1` GQA (`2` KV heads x `128` dim = `416 B/tok/layer`: `K = Q8_0` `272 B` preserving softmax routing accuracy + `V = Q4_0` `144 B` cutting V-cache size & bandwidth by `47.1%` while keeping `ggml-vulkan` `mmq` Flash-Attention active) caps all `39` sliding-window layers at `2,560` ring slots (`39.61 MiB` fixed) and `13` Global layers at `338.00 MiB`, requiring only **`377.61 MiB` total KV Direct RAM at `65,536` (`64K`) context** (`208.61 MiB` at `32K`) and lifting live PS5 Direct-RAM headroom to **`1,517.94 MiB`** (`+405.82 MiB` over baseline, well above the `>= 1,024 MiB` Direct and `>= 264 MiB` Flexible OS reserve floors).
3. **Native ATEM (`<atem:function_calls>`) + Deterministic GBNF Tool-Calling, 0-VRAM Unified-KV 3-Sequence `Tree-5` (`4-gram` + `3-gram` + `2-gram`) Session Suffix Automaton, `<|eot|>` BPE Cache, & 2-Layer `64K` Prefix / Live KV Continuation**:
   * Exact C++ implementation ([`glimmer15_atem_protocol.h`](native/glimmer15/glimmer15_atem_protocol.h)) of `models/templates/muse-glimmer.jinja` and `common/parsers/muse-glimmer.cpp`: renders OpenAI `tools` into ATEM schemas, separates `<|start|>assistant to=self<|message|>` reasoning into `reasoning_content`, parses `<atem:function_calls><atem:invoke ...>` into OpenAI `tool_calls` (JSON & SSE), enforces schema-valid tool invocations via `llama_sampler_init_grammar`, accelerates both greedy and GBNF tool-calling decode across the **entire `64K` (`0 .. 65,528`) context window** via a cross-turn `64K`-token multi-order (`head4_` `4-gram` prompt/identifier priority + `3-gram` + high-consensus `2-gram`) **Session Suffix Automaton + 0-VRAM Unified-KV (`kv_unified`) 3-Sequence (`{0, 1, 2}`) `Tree-5` Speculative Verification** with SWA masked-cell pruning (`qwen_context_iswa_prune_swa_before`, `< 1.5 MiB` Flexible RAM, `0 B` Direct RAM, `82.55%–84.83%` suffix acceptance / `67.51%–77.97%` combined hybrid acceptance), cuts `8K–21.5K`-token agent BPE tokenization from `~91 ms` to **`0.54–3.78 ms`** via a special-token-safe **`<|eot|>` Prefix BPE Cache + 1-pass `llama_tokenize`**, and eliminates `8K–21.5K+` agent system/tool-schema re-prefill latency across the full `64K` window via **Layer 1 In-Place Live GPU KV Continuation** (`0.002–0.32 ms` `llama_memory_seq_rm` trim + `39`-layer SWA-`2048` ring snapshot protection) and **Layer 2 Direct/Flexible-RAM (`>= 272 MiB` reserve) + `"MGPXSSD1"` NVMe `O_DIRECT` Shared Prefix Cache** (ISWA `> 2,048`-token SWA-pruned restore).

### Measured PlayStation 5 Hardware Throughput (`Title PPSA99195`, `:8088`, `65,536` (`64K`) Context)

* **Live PS5 Console Qualification Receipt**: [`docs/qualification-profile-b-resident.json`](docs/qualification-profile-b-resident.json) (`eboot-glimmer15_iq_hybrid_q8kv_swa2048_ub512_wave64.bin`, `19,430,426 B`, `sha256: 8d130ccca5127a2c3c2be57a602a019e4cf9e6df153247a408b96bb4a3aa50fa`, `673` lossless RADV driver tables `f5f3af5d64acb451f3eafafa42ae934eb93975bb4d7e75fb33bac4c2c6c83f01`, registered as an independent PS5 Home Screen application **`PS5 Muse Glimmer 1.5 (30B)`** alongside `PPSA99194` without overlap, and verified end-to-end up to `21,552`-token live multi-tool sessions as a local **OpenCode** coding agent backend).
* **Startup & Live PS5 Memory Headroom (`n_ctx = 65,536`, `n_ubatch = 512`, `kv_type = q8_0_q4_0`, `GlimmerEagle1L` `132.88 MiB` Direct-RAM Resident, `0 B/token` runtime SSD trunk streaming)**:
  * **Vulkan/RADV init**: `85.85 ms` | **5-Bank GDDR6 model upload (`7.9537 GiB`)**: `10,353.35 ms` (`10.35 s`) | **In-place `SOA4` GDDR6 transpose (`417` tensors = `7.9485 GiB`)**: `599.3 ms` (`14.24 GiB/s`) | **64K ISWA `Q8_0/Q4_0` context init**: `1,141.18 ms` | **`GlimmerEagle1L` draft step**: `1.15–1.27 ms/step`
  * **Effective Direct RAM Headroom**: **`1,148.50 MiB` during active `64K` + `n_ubatch = 512` + `GlimmerEagle1L` qualification (`1,128.50 MiB` raw free + `20.0 MiB` reclaimable prefix slots; `1,144.50 MiB` effective / `1,054.50 MiB` raw free while holding `90.0 MiB` of OpenCode shared `system + tools` prefixes directly in Direct RAM across `21,552`-token multi-turn `Grep`/`Read`/`Glob` tool-calling serving)** — strictly above the `>= 1,024 MiB` OS safety floor
  * **Free Flexible RAM**: **`394.00 MiB` during `64K` qualification (`362.00 MiB` free during `21,552`-token OpenCode multi-tool serving)** — strictly above the `>= 264 MiB` OS safety floor
  * **`token_embd.weight` `Q8_0` `ImmutableRowCache` (`7,072 B/row`)**: **`94.12%` hit rate (`22,604 / 24,015`)**

| Live PS5 Benchmark (`temperature = 0.0`, `n_ctx = 65,536` (`64K`), `n_ubatch = 512`, `GlimmerEagle1L` Active) | Measured Throughput | Details (`docs/qualification-profile-b-resident.json`) |
| --- | :---: | --- |
| **Cold Prompt Prefill (`1,388` / `4,998` / `10,183` tokens, `n_ubatch = 512`)** | **`164.69` / `162.23` / `152.44 tok/s`** | Unsplit `ub512` + `64x32` (`N <= 96`) & `128x128` (`N >= 97`) `SOA4` GEMM + `1024`-node submit coalescing (`vk_node_cap_splits: 96 -> 48`); `3/3` exact needles (`1323`, `2309`, `3737`) |
| **OpenCode `8.0K–21.5K`-Token Multi-Turn, Parallel-Tool, & `--continue` Reuse** | **`642.4 ms` TTFT / `25.88 tok/s` (`21.5K`)** | **`+23.2%` faster `21.5K` decode (`21.00 -> 25.88 tok/s`)** via 0-WC-read `kq_mask` staging; `21,452`-tok Live KV trim (`0.13 ms`), `77.97%` hybrid hit on parallel `Grep` + `3x Read` |
| **Japanese SSE Streaming Decode (Turn 1 `320` tok / Turn 2 Multi-turn)** | **`29.83` / `27.13 tok/s`** | **`+5.4%` faster Turn 2 (`25.73 -> 27.13 tok/s`)** via `GlimmerEagle1L` `_c2/_c3` (`1.268 ms/step`) + `0.26 ms` `276`-tok live KV trim |
| **English Distinct Technical Analysis Decode (`640` tokens)** | **`24.91 – 29.42 tok/s`** | **`24.91 tok/s` `640`-tok sustained (`+3.5%`, `1,989.5 ms` prefill)**; `27.51–29.42 tok/s` post-prefill decode (`29.42 tok/s` at `10.2K` context) |
| **Native ATEM `to=self` Deep Reasoning Decode (`896` tokens)** | **`27.38 tok/s`** | **`+21.5%` faster than Stage C (`22.54 -> 27.38 tok/s`)**; dedicated `reasoning_content` separation |
| **Structured JSON / Code Editing (Hybrid Suffix `Tree-5` + `GlimmerEagle1L`)** | **`47.80 – 58.80 tok/s`** | **`47.80 tok/s` on Bench 5 JSON patch** (`97.33%` suffix acceptance: `255 / 262`) & **`58.80 tok/s` (`84.26 ms/pass`)** peak `_c5`; `64K` `Tree-5` active past `2,554` tok |
| **ATEM + GBNF Grammar-Constrained Agent Tool Loop (Turn 1 Call / Turn 2 Synthesis)** | **`30.04` / `23.77 tok/s`** | **`> 30 tok/s` Turn 1 GBNF tool call**, **`925.3 ms` Turn 2 `97`-tok prefill** (`684 / 781` live KV `0.12 ms` + `<|eot|>` BPE reused) |

### Offline Host Verification (8 Suites, Zero PS5 Traffic)

```bash
python3 -B -m unittest -v \
  tests/test_development_policy.py \
  tests/test_driver_inputs.py \
  tests/test_glimmer15_contracts.py \
  tests/test_glimmer15_phase1.py \
  tests/test_glimmer15_phase2_shaders.py \
  tests/test_glimmer15_phase3_atem_and_cache.py \
  tests/test_glimmer15_phase4_self_and_server.py \
  tests/test_glimmer15_phase5_fusion_and_speculative.py
```

### Repository Map & License

* [`native/glimmer15/`](native/glimmer15/), [`native/app/`](native/app/) & [`native/driver/`](native/driver/) — `Muse-Glimmer-1.5-30B` dependency lock ([`dependencies.lock.json`](native/glimmer15/dependencies.lock.json)), compile-time 731-tensor / 5-bank layout audit ([`glimmer15_resident_layout.h`](native/glimmer15/glimmer15_resident_layout.h)), ATEM & GBNF protocol engine ([`glimmer15_atem_protocol.h`](native/glimmer15/glimmer15_atem_protocol.h)), headless OpenAI HTTP/SSE server (`:8088`), `7,072 B` `Q8_0` `ImmutableRowCache`, 38 Wave64 SPIR-V shaders, `"MGPXSSD1"` `O_DIRECT` SSD prefix cache, and static RADV platform bindings
* [`patches/`](patches/) — `llama.cpp` `inkling2` BPE pre-tokenizer & final-layer `muse-glimmer.cpp` prefill logit-cropping patch ([`0006-muse-glimmer-15-inkling2-and-prefill-crop.patch`](patches/llama/0006-muse-glimmer-15-inkling2-and-prefill-crop.patch)) plus native `O_DIRECT` model I/O & GGML Vulkan patches
* [`tools/`](tools/) & [`tests/`](tests/) — `glimmer15.py` (checkpoint & Unsloth `imatrix` acquisition/header verifier), `convert_glimmer15.py` (`ggml-quants.c` host shared library + Profile B packer), `build_glimmer15_openai_server.py` (`PPSA99195` signed SELF builder), `stage_glimmer15_runtime.py` (`/app0/glimmer15-runtime` stager), and 8 Python + C++20 + SPIR-V + PS5 ELF/SELF host verification suites (`39` tests)
* [`config/`](config/), [`web/`](web/) & [`docs/`](docs/README.md) — Guarded policy (`development.json`), title configuration (`PPSA99195`, port `8088`), `glimmer15_geometry.json`, browser telemetry UI, and technical documentation

Project-authored code is [MIT licensed](LICENSE); `meta-models/Muse-Glimmer-1.5-30B` model weights are released under Apache-2.0, and `PS5-Vulkan-Inference` retains its upstream GPL-3.0-or-later / Mesa MIT / LGPL-2.1-or-later terms. Unofficial community research project, unaffiliated with Sony or Meta.

---

## 日本語

1台の **PlayStation 5** 上で **Muse-Glimmer-1.5-30B**（`meta-models/Muse-Glimmer-1.5-30B` `@ 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`、Apache-2.0）をネイティブ実行するための実験的推論ランタイムおよびヘッドレス **OpenAI互換・ATEM/GBNF 自律エージェント Tool-Call 対応 HTTP/SSE APIサーバー**（専用Title `PPSA99195`、デフォルトポート `8088`、モデルID `muse-glimmer-1.5-30b`、**単体Profile B `profile_b_resident`**、デフォルト **`65,536`（`64K`）トークン**、`256 〜 65,536` 可変対応、PC上の **OpenCode** エージェント連携検証済み）です。

既存のPS5実機検証済み資産である以下プロジェクトを継承・完全分離して構築されています：

* **[`akiba-tokyo-jp/PS5-Vulkan-Inference`](https://github.com/akiba-tokyo-jp/PS5-Vulkan-Inference)**（`9c4bcc0e56b4473007485488831e12e3cc5ac7d3`、プロファイル `cumulative-compute-gl2-cache-fastwait`、専用Blake3 `RADV_PS5_PROFILE_CACHE_ID` 分離シェーダキャッシュ）
* **[`akiba-tokyo-jp/PS5-Qwen4`](https://github.com/akiba-tokyo-jp/PS5-Qwen4)**（`5e237873a4201d13484e282cd5aff0d0af4ea354`）および **[`akiba-tokyo-jp/PS5-Qwen-Flash-Next`](https://github.com/akiba-tokyo-jp/PS5-Qwen-Flash-Next)**（`33121b844490304ec308f8e9d62b0cdb009335ec`）

モデル重み・imatrix・ネイティブバイナリ・SDK・非公開provenance入力はリポジトリに含まれず、[`config/development.json`](config/development.json) の実機通信・デプロイフラグおよびCIはすべて無効（`false`）に固定されています。詳細は [ドキュメント案内](docs/README.md)・[プロジェクトステータス](docs/project-status.md)・[アーキテクチャ](docs/architecture.md)・[セットアップ手順](docs/getting-started.md) を参照してください。

### 単体Profile B（`profile_b_resident`）の構成とメモリ・SSD設計（総容量 約9.8〜10.0 GiB）

52層Denseモデルである `Muse-Glimmer-1.5-30B`（`hidden_size = 6656`, `intermediate_size = 19968`, `vocab_size = 202048`, `32/2` GQA `head_dim = 128`, Sigmoid Attention Gate `wqkv_gate`）に対し、**PS5 SSD容量を約10 GiB以内に抑えつつ、推論中のSSD重みストリーミング待ちをゼロ（`0 B/token`）にする単体Profile B**を採用しています：

* **52層トランク＋`output.weight` 完全GDDR6 Direct-RAM常駐（`730` テンソル = `8,540,197,120 B` = `7.9537 GiB`、5バンク `<= 1.987 GiB` 分割）**：
  * **13 Global Full-Attention層**（`l = 3, 7, ..., 51` の `q, k, v, gate, out`）：**`IQ4_XS`**（`561.13 MiB`）で長文検索・エージェント指示追従精度を保護。
  * **39 Sliding-Window Attention層**（`W = 2048` の `q, k, v, gate, out`）：**`IQ3_XXS`**（`1,601.21 MiB`）。
  * **前後端 8 Edge FFN層**（`l = 0..3, 48..51`）：`gate, up` **`IQ2_S`** ＋ `down` **`IQ3_XXS`**（`1,038.69 MiB`）。
  * **中間 44 Mid FFN層**（`l = 4..47`）：Unsloth calibration `imatrix` 適用 **`IQ2_XS`**（`4,836.31 MiB`）。
  * **`output.weight`**（`[6656, 202048]`）：**`IQ3_XXS`**（`490.97 MiB`、PS5単一バッファ上限 `1.987 GiB` 以内に余裕で収容）＋ 全 `313` Norm **`F32`**（`5.36 MiB`）。
* **`token_embd.weight` NVMe `O_DIRECT` ＋ Flexible-RAM `ImmutableRowCache`（`1` テンソル = `1,428,883,456 B` = `1.3308 GiB`、`Q8_0` `7,072 B/行`）**：
  * 入力トークン埋め込みのみをSSD配置＋Flexible RAMキャッシュ（`28.2 MiB`, `4,096` 行）とすることで、GPU Direct RAMを `1.33 GiB` 節約し、32K〜64Kコンテキスト時もOS安全マージン（`Direct >= 1,024 MiB` / `Flexible >= 264 MiB`）を厳守します。
* **Stage C 非対称 3:1 ISWA `K = Q8_0 / V = Q4_0` Flash-Attention KVキャッシュ（32K時 `208.61 MiB` ／ 64K時 `377.61 MiB`、`116.19 MiB` 削減）**：
  * Softmax 精度に直結する Key を `Q8_0`（`272 B/tok/層`）に保ったまま、線形加重平均される Value を `Q4_0`（`144 B/tok/層`、Vキャッシュ帯域・容量 `-47.1%`）に非対称量子化し、39層SWAリング（`39.61 MiB` 固定）＋13層Global（`338.00 MiB`）の合計を **64K時 `377.61 MiB`** に圧縮（`ggml-vulkan` `mmq` Flash-Attention 維持、実機 Direct RAM 実効ヘッドルーム **`1,517.94 MiB`** へ拡大）。
* **Stage A + B + Plan 1/2/4 + `GlimmerEagle1L` PS5 `gfx1013` 融合シェーダ（カスタム53変種＋ベース38本、全カスタムシェーダ `5.1〜23.9 KiB <= 32 KiB` SQC I-cache収容）・`16 KiB` GPU常駐 `IQ2/IQ3` LUTバッファ・インプレース `SOA4` 重み転置・`n_ubatch = 512` 端数分割なしPrefill ＆ ハイブリッド Suffix `Tree-5` + 1層GPU常駐 `GlimmerEagle1L` 投機デコード**：
  * **インプレース `SOA4` GDDR6重みタイル転置（`qwen_vk_transpose_tensors_soa4`）＆ `16 KiB` GPU常駐 `LutBuf4`（`g_qwen_glim_iq_lut_buf`）**：起動時に4スレッド AVX2 `VMOVNTDQA`（`qwen_wc_stream_copy_span`）で常駐 `417` 量子化行列（`8,534,579,456 B` = `7.9485 GiB`）を `597.5 ms`（`14.28 GiB/s`・追加VRAM `0 B`）で16B境界 `4行×2スーパーブロック` `SOA4` タイルへ転置するとともに、`IQ2_XS`/`IQ2_S`/`IQ3_XXS` 事前展開テーブルを `16 KiB` L0/GL2常駐バッファへ配置（`OpConstantComposite` 埋め込み・`decode_iq2_code16` ALU展開・GEMM起動時LDSバリアを全廃し、SPIR-Vを `-10〜12 KiB` 縮小、`IQ2_S` 符号ビット圧縮で `8` VGPR削減）。
  * **1層 GPU常駐 HASS蒸留ドラフトヘッド `GlimmerEagle1L`（`"MGEAG1L1"`, `127.49 MiB` `SOA4`, `1.15〜1.27 ms/step`、専用永続 `VkCommandPool`）＋ `_c2`/`_c3` 専用Wave64検証パイプライン**：5層 `DFlash-2`（`2.77B`）を Profile-B 実機量子化特徴量上の4エポック3ステップ自己供給HASS蒸留＋活性 `imatrix` 量子化により1層（`d_model = 6656`, `d_ff = 10240`, `32Q/2KV` GQA, Rank-`1024` `[Layer 1, Layer 25]` マルチ深さTapアダプタ、世代タグ付き `SWA-1024` `FP16` KVリング `ps5_glim_eagle_swa.comp`、毎ステップの一時Context生成・プール掃除を排除する専用永続 `VkCommandPool` / `vk_context`、合計 `132.88 MiB` Direct RAM・`>= 1,024 MiB` 安全下限ゲート付き）へ凝縮。本体 `output.weight` を共有する4-Wave64 融合インデックス付きショートリスト LM Head + 0-ULP `Q4AM` Top-2 縮約（`ps5_glim_eagle_lmh_sl.comp`, 静的 `8,192` + セッション動的 `row4_group` = `79.6〜99.5 MiB`）と `_c2`/`_c3` カーネル＋連続棄却EMAクールダウン制御により、未知自然文・推論でも `48.60%〜50.62%` 採択（ハイブリッド全体 `67.51%〜77.97%` 採択）を達成。
  * **Stage A 融合（`ps5_glim_pnp.comp` 3-way Post/Residual/Pre-RMSNorm `104` 回/step、`ps5_glim_qknorm_rope.comp` QK-RMSNorm+RoPE 融合、`HAS_GATE` 付き `ps5_glim_mmv.comp` `wog` 融合、単一 `waitForFences` 統合）** ＋ **`ps5_glim_qkvg.comp` / `ps5_glim_ffn_gu.comp`（`_c1`/`_c2`/`_c3` およびシングルパス `_c5` `84.26 ms/pass` = ピーク `58.80 tok/s`）** ＋ **占有率最適 2段階 `64×32`（`N = 6..96`, `3 Waves/SIMD`）＆ `128×128×32`（`N >= 97`, `2 Waves/SIMD`）`SOA4` バッチ GEMM（`ps5_glim_gemm_soa.comp`、`v_pk_fma_f16`、`prealloc_x` `~253.5 MiB` 削減）＋ `n_ubatch = 512` 端数32分割なし任意長 `<= 32` tok `flash_attn` サブチャンク分割 ＋ 初回Kick-off後 `1024` ノードPrefill Submit統合（`vk_node_cap_splits: 96 → 48`, `-50%`）＋ `set_input_kq_mask` L1/L2キャッシュ行ステージング（`Vulkan_Host` Write-Combinedメモリからの低速Readを100%排除し、`21.5K` OpenCodeデコードを `21.00 → 25.88 tok/s` へ `+23.2%` 高速化）** を統合。
  * Muse Glimmer 1.5 標準の **ATEMプロトコル** および **GBNF文法制約サンプリング** に加え、Flexible RAM `< 1.5 MiB`（Direct RAM `0 B`）の **`head4_` 4-gram 識別子優先インデックス付きセッション横断 Suffix Automaton ＋ `64K` 全域対応 Unified-KV 3系列（`{0, 1, 2}`）`Tree-5` 分岐並列検証（`qwen_context_iswa_prune_swa_before` により `kv_swa` のSWAマスク済み旧セル `< cur_pos - 2304` のみをインプレース刈り込みし、`kv_base` を完全保持したまま `2,560` tok超〜`64K` 全域で0-VRAM `Tree-5` 分岐を解放）**、**`<|eot|>` 境界セーフ Prefix BPE キャッシュ＋1パス `llama_tokenize`**、および64K全域で即応化する **2層KV再利用（①インプレースGPU KV継続 `0.002〜0.32 ms`、②Direct/Flexible RAM ＋ 昇格衝突防止付き `"MGPXSSD1"` NVMe SSD共通プレフィックス永続化）** を統合しています。

### PS5 実機ベンチマーク実測結果（専用Title `PPSA99195`、`:8088`、`65,536`（`64K`）コンテキスト、`n_ubatch = 512`、`GlimmerEagle1L` 有効）

* **PS5実機Qualificationレシート**：[`docs/qualification-profile-b-resident.json`](docs/qualification-profile-b-resident.json)（署名済みSELF `eboot.bin` `19,430,426 B`, `sha256: 8d130ccca5127a2c3c2be57a602a019e4cf9e6df153247a408b96bb4a3aa50fa`、673個のロスレスRADVドライバテーブル監査パス、全8系統・39項目のオフライン単体テストスイートパス、PC版 **OpenCode** からの `21,552` トークン規模マルチターン・並列 `Grep`/`3x Read`/`Glob` 連続ツール実行連携検証済み）。
* **起動時間 ＆ PS5実機メモリヘッドルーム（30Bモデル常駐＋`GlimmerEagle1L` `132.88 MiB` 常駐＋64K ISWA `K=Q8_0, V=Q4_0` KV＋`n_ubatch = 512` 稼働時）**：
  * **Vulkan初期化**：`85.85 ms` ／ **5バンクGDDR6重み転送（`7.9537 GiB`）**：`10.35 秒` ／ **インプレース `SOA4` 転置（`7.9485 GiB`）**：`0.599 秒`（`14.24 GiB/s`） ／ **64Kコンテキスト初期化**：`1.14 秒` ／ **`GlimmerEagle1L` 推論**：`1.15〜1.27 ms/step`
  * **Direct RAM 実効ヘッドルーム**：**64K + `n_ubatch = 512` + `GlimmerEagle1L` Qualification稼働時 `1,148.50 MiB`（空き `1,128.50 MiB` ＋ 回収可能Prefixスロット `20.0 MiB`、OpenCode `21,552` トークン連続ツール実行＋`90.0 MiB` Direct-RAM共通Prefix保持稼働時も実効 `1,144.50 MiB` / 空き `1,054.50 MiB` ＞ OS安全下限 `1,024 MiB`）**
  * **Flexible RAM 空き容量**：**Qualification時 `394.00 MiB`（OpenCode `21,552` トークン連続ツール稼働時も `362.00 MiB` 空き ＞ OS安全下限 `264 MiB`）**
  * **`token_embd.weight` `Q8_0` `ImmutableRowCache`（`7,072 B/行`）**：**ヒット率 `94.12%`（`22,604 / 24,015`）**

| PS5実機ベンチマーク項目（`temperature = 0.0`, `n_ctx = 65,536` (`64K`), `n_ubatch = 512`, `GlimmerEagle1L` 有効） | 実測スループット | 実測詳細（[`docs/qualification-profile-b-resident.json`](docs/qualification-profile-b-resident.json)） |
| --- | :---: | --- |
| **未キャッシュ長文Prefill（`1,388` / `4,998` / `10,183` tok, `n_ubatch = 512`）** | **`164.69` / `162.23` / `152.44 tok/s`** | `ub512` 端数分割なし ＋ `1024` ノードSubmit統合（`vk_node_cap_splits: 96→48`）、Needle 3/3 正解 |
| **OpenCode `8.0K〜21.5K` tok マルチターン・並列 `Grep`/`3x Read` 連続ツール往復** | **`TTFT 642.4 ms / 25.88 tok/s` (`21.5K`)** | **WC Read完全排除により `21.5K` デコード `21.00 → 25.88 tok/s`（`+23.2%`）**、`21,452` tok KV再利用 `0.13 ms`、並列ツール採択率 `77.97%` |
| **日本語SSEストリーミング連続生成（`320` tok / マルチターンTurn 2）** | **`29.83 tok/s` ／ `27.13 tok/s`** | **`GlimmerEagle1L` `1.268 ms/step` により Turn 2 `+5.4%` 高速化（`25.73 → 27.13 tok/s`）**、`276` tok Live KV再利用 `0.26 ms` |
| **英語技術解説 連続生成（`640` tok / Prefill直後短文）** | **`24.91 〜 29.42 tok/s`** | **640 tok連続 `24.91 tok/s`（`+3.5%`）・Prefill `1,989.5 ms`**、Prefill直後 `27.51〜29.42 tok/s` |
| **ATEM `to=self` 推論モード（`enable_thinking: true`, `896` tok）** | **`27.38 tok/s`** | **Stage C比 `+21.5%` 高速化（`22.54 → 27.38 tok/s`）**、`reasoning_content` 完全分離 |
| **構造化JSON・コード編集（ハイブリッド Suffix `Tree-5` + `GlimmerEagle1L`）** | **`47.80 〜 58.80 tok/s`** | **Bench 5 JSON編集 `47.80 tok/s`**（Suffix採択率 `97.33%`：`255 / 262`）、`2,554` tok超での `64K` `Tree-5` 稼働確認、5列 `_c5` ピーク **`58.80 tok/s`** |
| **ATEM + GBNF 厳密文法制約エージェント Tool-Calling（Turn 1 / Turn 2合成）** | **`30.04` ／ `23.77 tok/s`** | **Turn 1 `30.04 tok/s`（30 tok/s超維持）**、Turn 2 `97` tok Prefill **`925.3 ms`**（`684 / 781` tok `0.12 ms` 再利用） |

* **既存タイトルとの完全分離**：PS5ホーム画面上の独立ネイティブアプリ **`PS5 Muse Glimmer 1.5 (30B)`**（Title `PPSA99195`・ポート `8088`・`/data/ai/ps5-muse-glimmer-1.5`・`/app0/glimmer15-runtime`・マジック `"MGPXSSD1"` / `"MGEMQ801"`）として登録・稼働し、`PS5-Qwen4`（`PPSA99194`, `:8087`）および `PS5-Qwen-Flash-Next`（`PPSA99191`, `:8086`）と一切干渉せず共存します。

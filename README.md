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

1. **14 Custom 4-Wave64 Multi-Matrix Fused Decode Shaders + 38 RDNA 2 `gfx1013` Wave64 Compute Shaders (All `<= 32 KiB` SQC I-Cache)**:
   * **`ps5_glim_qkvg.comp` (`IQ3_XXS` & `IQ4_XS`, `_c1` / `_c5`)**: 4-Wave64 (`256`-thread, `16`-row/WG) fused `attn_q + attn_k + attn_v + wqkv_gate` projection (`8,704` rows = `544` exact workgroups; `20.8–30.0 KiB` SPIR-V) with direct-VGPR compile-time `c = 0..4` unrolling on `_c5` (eliminating ACO `m0` indirect VGPR indexing), writing 4 contiguous slabs for downstream `RMS_NORM_MUL_ROPE` and `SIGMOID_MUL` fusions.
   * **`ps5_glim_ffn_gu.comp` (`IQ2_XS` & `IQ2_S`, `_c1` / `_c5`)**: 4-Wave64 fused `ffn_gate + ffn_up + SwiGLU` kernel (`19,968` rows = `1,248` exact workgroups; `26.4–31.2 KiB` SPIR-V) combining paired dual-LDS `ds_read_b64` + 1-op RDNA 2 VOP3 `v_cndmask_b32` `-v` on `_c1` with direct-VGPR `c = 0..4` unrolling + compact branchless IEEE-754 sign-bit XOR on `_c5`, 8-row VMEM preload unrolling, `0%` superblock lane tail waste, and in-register `silu(gate) * up` (freeing `+78.7 MiB` Direct RAM).
   * **`ps5_glim_mmv.comp` (`IQ2_XS`, `IQ3_XXS`, `IQ4_XS`, `_c1` / `_c5`) & `ps5_rms_norm.comp` (`rms_norm_eq6656`)**: 4-Wave64 VMEM-preloaded `wo` / `ffn_down` / `output.weight` projection (`12.7–24.5 KiB` SPIR-V) with direct-VGPR unrolled `_c5`, plus `13 x 512` VGPR-cached single-read `rms_norm_eq6656`, paired with `16,384` persistent `VkDescriptorSet`s, dual-flight `N = 256` GEMM prefill (`32`-token `flash_attn` sub-chunking), monotonic softcap elision, and GPU Top-2 `qwen_argmax_m` (`4 KiB/tok` zero-submit `VMOVNTDQA` UMA readback).
2. **3:1 ISWA (`39` SWA `W = 2048` + `13` Global NoPE) `Q8_0` Flash-Attention KV Cache (`272.80 MiB` at `32K`, `493.80 MiB` at `64K`)**:
   * `16:1` GQA (`2` KV heads x `128` dim = `544 B/tok/layer` in `Q8_0` with `LLAMA_ATTN_ROT_DISABLE=1`) caps all `39` sliding-window layers at `2,560` ring slots (`51.80 MiB` fixed), requiring only **`272.80 MiB` total KV Direct RAM at `32,768` context** (`493.80 MiB` at `65,536` context) while preserving **`>= 1,024 MiB` Direct RAM** and **`>= 264 MiB` Flexible RAM** OS reserve floors.
3. **Native ATEM (`<atem:function_calls>`) + Deterministic GBNF Tool-Calling, 0-VRAM Unified-KV `Tree-5` Session Suffix Automaton, `<|eot|>` BPE Cache, & 2-Layer `64K` Prefix / Live KV Continuation**:
   * Exact C++ implementation ([`glimmer15_atem_protocol.h`](native/glimmer15/glimmer15_atem_protocol.h)) of `models/templates/muse-glimmer.jinja` and `common/parsers/muse-glimmer.cpp`: renders OpenAI `tools` into ATEM schemas, separates `<|start|>assistant to=self<|message|>` reasoning into `reasoning_content`, parses `<atem:function_calls><atem:invoke ...>` into OpenAI `tool_calls` (JSON & SSE), enforces schema-valid tool invocations via `llama_sampler_init_grammar`, accelerates both greedy and GBNF tool-calling decode via a cross-turn `64K`-token multi-order (`3-gram` + high-consensus `2-gram`) **Session Suffix Automaton + 0-VRAM Unified-KV (`kv_unified`) 2-Sequence `Tree-5` Speculative Verification** (`< 1.2 MiB` Flexible RAM, `0 B` Direct RAM), cuts `8K`-token agent BPE tokenization from `~91 ms` to **`0.54–1.43 ms` (`63.6x–169x` faster)** via a special-token-safe **`<|eot|>` Prefix BPE Cache + 1-pass `llama_tokenize`**, and eliminates `8K+` agent system/tool-schema re-prefill latency across the full `64K` window via **Layer 1 In-Place Live GPU KV Continuation** (`0.002–0.18 ms` `llama_memory_seq_rm` trim + `39`-layer SWA-`2048` ring snapshot protection) and **Layer 2 Direct/Flexible-RAM (`>= 272 MiB` reserve) + `"MGPXSSD1"` NVMe `O_DIRECT` Shared Prefix Cache** (ISWA `> 2,048`-token SWA-pruned restore).

### Measured PlayStation 5 Hardware Throughput (`Title PPSA99195`, `:8088`, `65,536` (`64K`) Context)

* **Live PS5 Console Qualification Receipt**: [`docs/qualification-profile-b-resident.json`](docs/qualification-profile-b-resident.json) (`eboot-glimmer15_iq_hybrid_q8kv_swa2048_ub512_wave64.bin`, `18,712,202 B`, `sha256: 851b505de64781a7c8d34b2149e2950ca122f8231218446f21ab9305c6809c7a`, `673` lossless RADV driver tables `f5f3af5d64acb451f3eafafa42ae934eb93975bb4d7e75fb33bac4c2c6c83f01`, registered as an independent PS5 Home Screen application **`PS5 Muse Glimmer 1.5 (30B)`** alongside `PPSA99194` without overlap, and verified end-to-end as a local **OpenCode** coding agent backend).
* **Startup & Live PS5 Memory Headroom (`n_ctx = 65,536`, `n_ubatch = 256`, `kv_type = q8_0`, `0 B/token` runtime SSD trunk streaming)**:
  * **Vulkan/RADV init**: `82.99 ms` | **5-Bank GDDR6 model upload (`7.9537 GiB`)**: `10,271.74 ms` (`10.27 s`) | **64K ISWA `Q8_0` context init**: `1,276.62 ms`
  * **Effective Direct RAM Headroom**: **`1,112.12 MiB` during active `64K` qualification (`1,076.12 MiB` free + `36.0 MiB` reclaimable prefix slots; `1,110.12 MiB` effective / `1,034.12 MiB` raw free under `8.3K`-token OpenCode tool-calling serving)** — strictly above the `>= 1,024 MiB` OS safety floor
  * **Free Flexible RAM**: **`395.00 MiB` (`299.00 MiB` free while holding an active `96.0 MiB` / `7,968`-token OpenCode shared `system + tools` prefix slot)** — strictly above the `>= 264 MiB` OS safety floor
  * **`token_embd.weight` `Q8_0` `ImmutableRowCache` (`7,072 B/row`)**: **`93.50%` hit rate** (`20,084 / 21,480` rows)

| Live PS5 Benchmark (`temperature = 0.0`, `n_ctx = 65,536` (`64K`)) | Measured Throughput | Details (`docs/qualification-profile-b-resident.json`) |
| --- | :---: | --- |
| **Cold Prompt Prefill (`1,388` / `4,998` / `10,183` tokens, `n_ubatch = 256`)** | **`152.65` / `152.91` / `145.76 tok/s`** | **`+25.0% – +25.8%`** faster prefill; `100%` needle accuracy up to `10,183` tokens (`1323`, `2309`, `3737`) |
| **OpenCode `8.0K–8.3K`-Token Multi-Turn & New-Session TTFT (`7,968`–`8,028` tok)** | **`276.1 ms` / `522.1 ms` TTFT** | **`210.1x` faster** multi-turn (`1.8 µs` live GPU KV trim + `1.43 ms` `<|eot|>` BPE cache) & **`106.5x` faster** brand-new session Turn-1 (`0.54 ms` BPE cache vs `55.6 s`) |
| **Japanese SSE Streaming Decode (Turn 1 `320` tok / Turn 2 Multi-turn)** | **`26.15` / `24.05 tok/s`** | Clean ATEM SSE recipient stripping + in-place `0.25 ms` live GPU KV continuation (`276` tok reused) |
| **English Distinct Technical Analysis Decode (`640` tokens)** | **`21.33 – 26.48 tok/s`** | `21.33 tok/s` (`640` tok sustained) / `24.85 – 26.48 tok/s` (post-prefill decode) |
| **Native ATEM `to=self` Deep Reasoning Decode (`896` tokens)** | **`22.55 tok/s`** | Dedicated `reasoning_content` channel separation (`enable_thinking: true`) |
| **Structured JSON / Code Editing (0-VRAM Width-5 / `Tree-5` Suffix Automaton)** | **`46.17 tok/s`** | **`+36.6%` speedup** (`97.36%` draft acceptance: `258 / 265` accepted; direct-VGPR unrolled `_c5`) |
| **ATEM + GBNF Grammar-Constrained Agent Tool Loop (Turn 1 Call / Turn 2 Synthesis)** | **`26.78` / `21.38 tok/s`** | **`+30.1%` faster** GBNF tool call + **`6.35x` faster** Turn-2 TTFT (`867.0 ms`, `684 / 781` KV + BPE reused in `2.44 ms` tokenize) |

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
* [`tools/`](tools/) & [`tests/`](tests/) — `glimmer15.py` (checkpoint & Unsloth `imatrix` acquisition/header verifier), `convert_glimmer15.py` (`ggml-quants.c` host shared library + Profile B packer), `build_glimmer15_openai_server.py` (`PPSA99195` signed SELF builder), `stage_glimmer15_runtime.py` (`/app0/glimmer15-runtime` stager), and 8 Python + C++20 + SPIR-V + PS5 ELF/SELF host verification suites (`33` tests)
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
* **3:1 ISWA `Q8_0` Flash-Attention KVキャッシュ（32K時 `272.80 MiB` ／ 64K時 `493.80 MiB`）**：
  * 39層のSWA層KVがリングバッファ（`2,560` スロット = `51.80 MiB` 固定）で頭打ちになるため、32Kコンテキストでも合計 `272.80 MiB` という極小メモリで動作します。
* **PS5 `gfx1013` 4-Wave64 融合シェーダ（新規14変種＋既存38本、全カスタムDecodeシェーダ `<= 32 KiB` SQC I-cache収容）＆ 0-VRAM Unified-KV `Tree-5` セッション Suffix Automaton**：
  * **`ps5_glim_qkvg.comp`（4行列融合 `wq+wk+wv+wqkv_gate`）**、**`ps5_glim_ffn_gu.comp`（8行VMEM先読みアンロール＋`ffn_gate+ffn_up+SwiGLU` レジスタ内融合、`_c1` の2並列LDS＋VOP3 `v_cndmask_b32` と `_c5` の直接VGPRアンロール＋分岐レスIEEE-754符号XORを両立し、中間バッファ削減で Direct RAM `+78.7 MiB` 解放）**、**`ps5_glim_mmv.comp`（4-Wave64 高占有率＋直接VGPRアンロール `wo`/`ffn_down`/`output`）** を実装し、`16,384` 個の永続 `VkDescriptorSet` キャッシュ・`N = 256` 非同期2バッチPrefillパイプライン（`flash_attn` 32トークン分割で Direct RAM 膨張を防止）・単調 `tanh` ソフトキャップ省略・GPU Top-2 `qwen_argmax_m`（`4 KiB/tok` UMA `VMOVNTDQA` ゼロサブミット読出し）を有効化。
  * Muse Glimmer 1.5 標準の **ATEMプロトコル** および **GBNF文法制約サンプリング** に加え、Flexible RAM `< 1.2 MiB`（Direct RAM `0 B`）でターンを跨いで文脈・ATEMタグ・コード構文を多段索引化する **セッション横断 Suffix Automaton ＋ Unified-KV 2系列 `Tree-5` 分岐並列検証（GBNF併用対応）**、`8,000+` トークン級プロンプトのBPEトークナイズを `~91 ms → 0.54〜1.43 ms`（`63.6〜169倍`高速）へ短縮する **`<|eot|>` 境界セーフ Prefix BPE キャッシュ＋1パス `llama_tokenize`**、および64K全域で即応化する **2層KV再利用（①インプレースGPU KV継続 `0.002〜0.18 ms` ＋ 39層SWAリング保護、②Flexible RAMフォールバック `>= 272 MiB` 予約 ＋ `"MGPXSSD1"` NVMe SSD共通プレフィックス永続化）** を統合しています。

### PS5 実機ベンチマーク実測結果（専用Title `PPSA99195`、`:8088`、`65,536`（`64K`）コンテキスト）

* **PS5実機Qualificationレシート**：[`docs/qualification-profile-b-resident.json`](docs/qualification-profile-b-resident.json)（署名済みSELF `eboot.bin` `18,712,202 B`, `sha256: 851b505de64781a7c8d34b2149e2950ca122f8231218446f21ab9305c6809c7a`、673個のロスレスRADVドライバテーブル監査パス、全8系統・33項目のオフライン単体テストスイートパス、PC版 **OpenCode** からのマルチターン・新規セッション・ローカルファイルツール実行連携検証済み）。
* **起動時間 ＆ PS5実機メモリヘッドルーム（30Bモデル常駐＋64K ISWA `Q8_0` KV稼働時）**：
  * **Vulkan初期化**：`82.99 ms` ／ **5バンクGDDR6重み転送（`7.9537 GiB`）**：`10.27 秒`（`10,271.74 ms`） ／ **64Kコンテキスト初期化**：`1.28 秒`（`1,276.62 ms`）
  * **Direct RAM 実効ヘッドルーム**：**64K Qualification稼働時 `1,112.12 MiB`（空き `1,076.12 MiB` ＋ 回収可能Prefixスロット `36.0 MiB`、OpenCode `8.3K` トークン＋ツール実行稼働時も実効 `1,110.12 MiB` / 空き `1,034.12 MiB` ＞ OS安全下限 `1,024 MiB`）**
  * **Flexible RAM 空き容量**：**`395.00 MiB`（OpenCode `7,968` トークン＝`96.0 MiB` 共通Prefixスロット保持中も空き `299.00 MiB` ＞ OS安全下限 `264 MiB`）**
  * **`token_embd.weight` `Q8_0` `ImmutableRowCache`（`7,072 B/行`）**：**ヒット率 `93.50%`**

| PS5実機ベンチマーク項目（`temperature = 0.0`, `n_ctx = 65,536` (`64K`)） | 実測スループット | 実測詳細（[`docs/qualification-profile-b-resident.json`](docs/qualification-profile-b-resident.json)） |
| --- | :---: | --- |
| **未キャッシュ長文Prefill（`1,388` / `4,998` / `10,183` tok, `n_ubatch = 256`）** | **`152.65` / `152.91` / `145.76 tok/s`** | **ベースライン比 `+25.0% 〜 +25.8%` 高速化**、`10,183` tok まで数値抽出 3/3 全問正解 |
| **OpenCode `8.0K〜8.3K` tok マルチターン＆新規セッション即応化** | **`TTFT 276.1 ms` ／ `522.1 ms`** | **マルチターン `210.1倍` 高速化**（`1.8 µs` GPU KV継続＋`1.43 ms` `<|eot|>` BPE再利用）・**完全新規セッションTurn 1も `106.5倍` 高速化**（従来 `55.6秒` → `0.52秒`） |
| **日本語SSEストリーミング連続生成（`320` tok / マルチターンTurn 2）** | **`26.15 tok/s` ／ `24.05 tok/s`** | Turn 2でインプレースGPU KV `276` トークン（`0.25 ms`）＋`<|eot|>` BPE再利用 |
| **英語技術解説 連続生成（`640` tok / Prefill直後短文）** | **`21.33 〜 26.48 tok/s`** | SSD重みストリーミング `0 B/token` による64K時でも劣化ゼロの連続デコード |
| **ATEM `to=self` 推論モード（`enable_thinking: true`, `896` tok）** | **`22.55 tok/s`** | `reasoning_content` への思考ストリーム完全分離 |
| **構造化JSON・コード編集（0-VRAM Width-5 / `Tree-5` Suffix Automaton）** | **`46.17 tok/s`** | **初期比 `+36.6%` 高速化**（**採択率 `97.36%`**：`258 / 265` 採択、直接VGPRアンロール `_c5`） |
| **ATEM + GBNF 厳密文法制約エージェント Tool-Calling（Turn 1 / Turn 2合成）** | **`26.78` ／ `21.38 tok/s`** | **Tool-Call生成 `+30.1%` 高速化** ＋ **Turn 2 TTFT `6.35倍` 高速化**（`867.0 ms`, `684 / 781` tok 再利用・`2.44 ms` BPE） |

* **既存タイトルとの完全分離**：PS5ホーム画面上の独立ネイティブアプリ **`PS5 Muse Glimmer 1.5 (30B)`**（Title `PPSA99195`・ポート `8088`・`/data/ai/ps5-muse-glimmer-1.5`・`/app0/glimmer15-runtime`・マジック `"MGPXSSD1"` / `"MGEMQ801"`）として登録・稼働し、`PS5-Qwen4`（`PPSA99194`, `:8087`）および `PS5-Qwen-Flash-Next`（`PPSA99191`, `:8086`）と一切干渉せず共存します。

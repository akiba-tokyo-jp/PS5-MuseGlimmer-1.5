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

1. **10 New/Specialized RDNA 2 `gfx1013` Wave64 Compute Shaders (`38` Custom Shaders Total, All Custom Decode Kernels `< 32 KiB` SQC I-Cache)**:
   * **`ps5_rms_norm.comp` (`rms_norm_eq6656`)**: `13 x 512` VGPR-cached two-pass Wave64 subgroup reduction for `hidden_size = 6656` (`27,540 B` / `31,120 B` SPIR-V), eliminating second-pass GDDR6 re-reads across all `209` RMSNorms per token.
   * **`ps5_iq4_xs_vec.comp`**: 0-LDS, 0-barrier SGPR bitfield `kvalues_iq4nl` LUT + hoisted multi-column `B` vector loads (`10,872 B` / `11,832 B` SPIR-V).
   * **`ps5_iq2_s_vec.comp`**: Lossless 2-bit ternary-packed `uint ps5_iq2s_packed32[512]` LUT decoding `{0x08, 0x19, 0x2b}` via `8 + 17*t + (t >> 1)` (`23,820 B` / `24,764 B` SPIR-V, cutting upstream's `44.1 KiB` `uvec2[1024]` table overflow below the `32 KiB` RDNA 2 SQC I-cache ceiling).
   * **`ps5_iq3_xxs_vec.comp` & `ps5_iq2_xs_vec.comp`**: Hoisted multi-column `B` loads across `NUM_ROWS = 2` for single-token decode and Width-4 PLD batch verification (`15,980 B`–`24,908 B` SPIR-V).
2. **3:1 ISWA (`39` SWA `W = 2048` + `13` Global NoPE) `Q8_0` Flash-Attention KV Cache (`272.80 MiB` at `32K`, `493.80 MiB` at `64K`)**:
   * `16:1` GQA (`2` KV heads x `128` dim = `544 B/tok/layer` in `Q8_0` with `LLAMA_ATTN_ROT_DISABLE=1`) caps all `39` sliding-window layers at `2,560` ring slots (`51.80 MiB` fixed), requiring only **`272.80 MiB` total KV Direct RAM at `32,768` context** (`493.80 MiB` at `65,536` context) while preserving **`>= 1,024 MiB` Direct RAM** and **`>= 264 MiB` Flexible RAM** OS reserve floors.
3. **Native ATEM (`<atem:function_calls>`) + Deterministic GBNF Grammar-Constrained Tool-Calling & `<|eot|>` Multi-Turn Prefix Reuse**:
   * Exact C++ implementation ([`glimmer15_atem_protocol.h`](native/glimmer15/glimmer15_atem_protocol.h)) of `models/templates/muse-glimmer.jinja` and `common/parsers/muse-glimmer.cpp`: renders OpenAI `tools` into ATEM schemas, separates `<|start|>assistant to=self<|message|>` reasoning into `reasoning_content`, parses `<atem:function_calls><atem:invoke ...>` into OpenAI `tool_calls` (both non-streaming JSON and SSE streaming deltas), enforces schema-valid tool invocations via `llama_sampler_init_grammar`, crops final-layer (`il == 51`) prefill `wqkv_gate`/`wo`/`ffn`/`output` to `inp_out_ids`, persists KV prefix checkpoints to NVMe `O_DIRECT` (`"MGPXSSD1"`), and accelerates repetitive code/JSON spans via 0-VRAM 2-Way `131K` `8/12/16-gram` Width-4 PLD batch verification.

### Measured PlayStation 5 Hardware Throughput (`Title PPSA99195`, `:8088`, `65,536` (`64K`) Context)

* **Live PS5 Console Qualification Receipt**: [`docs/qualification-profile-b-resident.json`](docs/qualification-profile-b-resident.json) (`eboot-glimmer15_iq_hybrid_q8kv_swa2048_ub512_wave64.bin`, `18,326,810 B`, `sha256: a6046078d5a1559e3b9d8d32d99b2eca25de63aa0705506de6d335dbad80335c`, `673` lossless RADV driver tables `f5f3af5d64acb451f3eafafa42ae934eb93975bb4d7e75fb33bac4c2c6c83f01`, registered as an independent PS5 Home Screen application **`PS5 Muse Glimmer 1.5 (30B)`** alongside `PPSA99194` without overlap, and verified end-to-end as a local **OpenCode** coding agent backend).
* **Startup & Live PS5 Memory Headroom (`n_ctx = 65,536`, `n_ubatch = 256`, `kv_type = q8_0`, `0 B/token` runtime SSD trunk streaming)**:
  * **Vulkan/RADV init**: `85.45 ms` | **5-Bank GDDR6 model upload (`7.9537 GiB`)**: `10,312.94 ms` (`10.31 s`) | **64K ISWA `Q8_0` context init**: `1,269.62 ms`
  * **Effective Direct RAM Headroom**: **`1,165.94 MiB` at boot (`1,041.44 MiB` including reclaimable `34.0 MiB` prefix slots during active serving; `1,804.94 MiB` at `32K`)** — satisfies the `>= 1,024 MiB` OS safety floor
  * **Free Flexible RAM**: **`395.00 – 423.00 MiB`** — well above the `264 MiB` OS safety floor
  * **`token_embd.weight` `Q8_0` `ImmutableRowCache` (`7,072 B/row`)**: **`91.51% – 96.69%` hit rate**

| Live PS5 Benchmark (`temperature = 0.0`, `n_ctx = 65,536` (`64K`)) | Measured Throughput | Details (`docs/qualification-profile-b-resident.json`) |
| --- | :---: | --- |
| **Cold Prompt Prefill (`1,388` / `4,998` / `10,183` tokens, `n_ubatch = 256`)** | **`121.78` / `121.54` / `116.62 tok/s`** | `100%` needle-in-a-haystack accuracy up to `10,183` tokens (`1323`, `2309`, `3737`) |
| **`"MGPXSSD1"` NVMe SSD & Direct-RAM Prefix Cache Reuse** | **`53.26 ms` restore** (`576` tok reused) | `3.39x` faster multi-turn tool synthesis prefill (`458.31 ms` cross-boot SSD TTFT) |
| **Japanese SSE Streaming Sustained Decode (`320` tokens)** | **`23.60 tok/s`** | Turn 2 multi-turn Direct-RAM prefix reuse (`256` tok): **`21.53 tok/s`** |
| **English Distinct Technical Analysis Decode (`640` tokens)** | **`20.73 – 22.97 tok/s`** | `20.73 tok/s` (`640` tok with `to=self` plan) / `22.97 tok/s` (`256` tok direct decode) |
| **Native ATEM `to=self` Deep Reasoning Decode (`896` tokens)** | **`21.80 tok/s`** | Dedicated `reasoning_content` channel separation (`enable_thinking: true`) |
| **Structured JSON / Code Editing (0-VRAM 2-Way `131K` Width-4 PLD)** | **`33.81 – 38.32 tok/s`** | **`97.07%` draft acceptance** (`232 / 239` accepted, `76` full Width-4 single-pass steps) |
| **ATEM + GBNF Grammar-Constrained Agent Tool Loop (OpenCode & SSE)** | **`20.56` / `20.35 tok/s`** | Exact Top-64 greedy GBNF shortlist + `to=commentary` live progress + `tool_calls` |

### Offline Host Verification (7 Suites, Zero PS5 Traffic)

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

### Repository Map & License

* [`native/glimmer15/`](native/glimmer15/), [`native/app/`](native/app/) & [`native/driver/`](native/driver/) — `Muse-Glimmer-1.5-30B` dependency lock ([`dependencies.lock.json`](native/glimmer15/dependencies.lock.json)), compile-time 731-tensor / 5-bank layout audit ([`glimmer15_resident_layout.h`](native/glimmer15/glimmer15_resident_layout.h)), ATEM & GBNF protocol engine ([`glimmer15_atem_protocol.h`](native/glimmer15/glimmer15_atem_protocol.h)), headless OpenAI HTTP/SSE server (`:8088`), `7,072 B` `Q8_0` `ImmutableRowCache`, 38 Wave64 SPIR-V shaders, `"MGPXSSD1"` `O_DIRECT` SSD prefix cache, and static RADV platform bindings
* [`patches/`](patches/) — `llama.cpp` `inkling2` BPE pre-tokenizer & final-layer `muse-glimmer.cpp` prefill logit-cropping patch ([`0006-muse-glimmer-15-inkling2-and-prefill-crop.patch`](patches/llama/0006-muse-glimmer-15-inkling2-and-prefill-crop.patch)) plus native `O_DIRECT` model I/O & GGML Vulkan patches
* [`tools/`](tools/) & [`tests/`](tests/) — `glimmer15.py` (checkpoint & Unsloth `imatrix` acquisition/header verifier), `convert_glimmer15.py` (`ggml-quants.c` host shared library + Profile B packer), `build_glimmer15_openai_server.py` (`PPSA99195` signed SELF builder), `stage_glimmer15_runtime.py` (`/app0/glimmer15-runtime` stager), and 7 Python + C++20 + SPIR-V + PS5 ELF/SELF host verification suites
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
* **PS5 `gfx1013` Wave64 専用シェーダ（計38本、全カスタムDecodeシェーダ `< 32 KiB` SQC I-cache収容）＆ ATEM / GBNF Tool-Calling サーバー**：
  * `rms_norm_eq6656`（13×512 VGPRキャッシュ2パス縮約）、0-LDS SGPRビットフィールド `ps5_iq4_xs_vec.comp`、2-bit三値圧縮LUT `ps5_iq2_s_vec.comp`（`44.1 KiB → 23.8 KiB`）、Bベクトル事前ロード済み `ps5_iq3_xxs_vec.comp` / `ps5_iq2_xs_vec.comp` を実装。
  * Muse Glimmer 1.5 標準の **ATEMプロトコル**（`to=self` 思考分離 `reasoning_content` ＋ `<atem:function_calls>` → OpenAI `tool_calls` 変換）および **GBNF文法制約サンプリング**、最終層Prefillロジットクロップ、`O_DIRECT` SSD Prefixキャッシュ（`"MGPXSSD1"`）、0-VRAM 2-Way `131K` `8/12/16-gram` Width-4 PLD一括検証を統合しています。

### PS5 実機ベンチマーク実測結果（専用Title `PPSA99195`、`:8088`、`65,536`（`64K`）コンテキスト）

* **PS5実機Qualificationレシート**：[`docs/qualification-profile-b-resident.json`](docs/qualification-profile-b-resident.json)（署名済みSELF `eboot.bin` `18,326,810 B`, `sha256: a6046078d5a1559e3b9d8d32d99b2eca25de63aa0705506de6d335dbad80335c`、673個のロスレスRADVドライバテーブル監査パス、全7系統・27項目のオフライン単体テストスイートパス、PC版 **OpenCode** からの `Thinking`・`commentary`・ローカルファイルツール実行連携検証済み）。
* **起動時間 ＆ PS5実機メモリヘッドルーム（30Bモデル常駐＋64K ISWA `Q8_0` KV稼働時）**：
  * **Vulkan初期化**：`85.45 ms` ／ **5バンクGDDR6重み転送（`7.9537 GiB`）**：`10.31 秒`（`10,312.94 ms`） ／ **64Kコンテキスト初期化**：`1.27 秒`（`1,269.62 ms`）
  * **Direct RAM 実効ヘッドルーム**：**起動時 `1,165.94 MiB`（推論・Prefixキャッシュ保持中も回収可能スロット込み `1,041.44 MiB` ＞ OS安全下限 `1,024 MiB`、32K時は `1,804.94 MiB`）**
  * **Flexible RAM 空き容量**：**`395.00 〜 423.00 MiB`**（OS安全下限 `264 MiB` に対し `131 MiB` 以上の余裕）
  * **`token_embd.weight` `Q8_0` `ImmutableRowCache`（`7,072 B/行`）**：**ヒット率 `91.51% 〜 96.69%`**

| PS5実機ベンチマーク項目（`temperature = 0.0`, `n_ctx = 65,536` (`64K`)） | 実測スループット | 実測詳細（[`docs/qualification-profile-b-resident.json`](docs/qualification-profile-b-resident.json)） |
| --- | :---: | --- |
| **未キャッシュ長文Prefill（`1,388` / `4,998` / `10,183` tok, `n_ubatch = 256`）** | **`121.78` / `121.54` / `116.62 tok/s`** | `10,183` トークンまで最終チェックポイント数値抽出 3/3 全問正解 |
| **`"MGPXSSD1"` SSD ＆ Direct-RAM Prefixキャッシュ再利用** | **`53.26 ms` で `576` tok 復元** | マルチターンエージェント2ターン目のPrefill時間を `3.39倍` 短縮（SSD復元 TTFT `0.46秒`） |
| **日本語SSEストリーミング連続生成（`320` tok / マルチターンTurn 2）** | **`23.60 tok/s` ／ `21.53 tok/s`** | Turn 2でDirect-RAM Prefix `256` トークン再利用 |
| **英語技術解説 連続生成（`640` tok / ダイレクト `256` tok）** | **`20.73 〜 22.97 tok/s`** | SSD重みストリーミング `0 B/token` による64K時でも劣化ゼロの連続デコード |
| **ATEM `to=self` 推論モード（`enable_thinking: true`, `896` tok）** | **`21.80 tok/s`** | `reasoning_content` への思考ストリーム完全分離 |
| **構造化JSON・コード編集（0-VRAM 2-Way `131K` Width-4 PLD有効時）** | **`33.81 〜 38.32 tok/s`** | **ドラフト採択率 `97.07%`**（`232 / 239` 採択、4トークン一括検証 `76` ステップ） |
| **ATEM + GBNF 厳密文法制約エージェント Tool-Calling（OpenCode / SSE）** | **`20.56` ／ `20.35 tok/s`** | 厳密Top-64 GBNFショートリスト＋`to=commentary` 進捗通知＋`tool_calls` 発火 |

* **既存タイトルとの完全分離**：PS5ホーム画面上の独立ネイティブアプリ **`PS5 Muse Glimmer 1.5 (30B)`**（Title `PPSA99195`・ポート `8088`・`/data/ai/ps5-muse-glimmer-1.5`・`/app0/glimmer15-runtime`・マジック `"MGPXSSD1"` / `"MGEMQ801"`）として登録・稼働し、`PS5-Qwen4`（`PPSA99194`, `:8087`）および `PS5-Qwen-Flash-Next`（`PPSA99191`, `:8086`）と一切干渉せず共存します。

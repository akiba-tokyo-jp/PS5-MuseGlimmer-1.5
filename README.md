# PS5 Muse Glimmer 1.5

**[日本語](#日本語) | [English](#english)**

![Dual-PS5 Full 4.25-bit Cluster Architecture](docs/dual_ps5_setup.png)

---

## 日本語

**PlayStation 5** の統合メモリ（GDDR6 `448 GB/s`）と RDNA 2 GPU（`gfx1013`）上で、300億パラメータ・52層 Dense LLM **Muse-Glimmer-1.5-30B**（`meta-models/Muse-Glimmer-1.5-30B`、Apache-2.0）をネイティブ実行する推論エンジン ＆ **OpenAI互換 HTTP/SSE APIサーバー**（専用Title `PPSA99195`、デフォルトポート `8088`）です。

PC側のGPUを一切使わずに、PC上の **OpenCode** などのコーディングエージェントや任意のOpenAI互換クライアントからローカルLLMサーバーとして利用できます。

### ひと目でわかる構成比較（2台構成 vs 1台構成）

本リポジトリは、**PS5を2台繋いで量子化劣化のない Full 4.25-bit（`IQ4_XS`）で高速動作させる「2台構成（メイン）」** と、**PS5 1台の16GBメモリ内に全52層を収める「1台構成（2-bit ハイブリッド）」** の2つの構成をサポートしています。

| 項目 | **PS5 × 2台構成（メイン / 推奨）** | **PS5 × 1台構成（単体完結）** |
| --- | --- | --- |
| **設計コンセプト** | 全52層を劣化なしの **Full 4.25-bit** で2台に分割常駐 | 16GB 1台に全52層を収める **2-bit ハイブリッド** 常駐 |
| **統合メモリ合計** | **32 GB GDDR6**（16 GB × 2台） | **16 GB GDDR6**（16 GB × 1台） |
| **重みの量子化精度** | 全52層＋LM Head すべて **`IQ4_XS`（4.25 bit）** | Attention・端層 `IQ4_XS` / `IQ3_XXS` ＋ 中間FFN **`IQ2_XS` / `IQ2_S`（平均 約2.5 bit）** |
| **最大コンテキスト長** | **`131,072` トークン（`128K`）** | **`65,536` トークン（`64K`）** |
| **先読み（投機デコード）** | 公式 **5層 `DFlash-2`**（`1.80 GiB`・Dynamic `CTree-6`）＋ Suffix Fast-Fire | 蒸留 **1層 `GlimmerEagle1L`**（`133 MiB`）＋ Suffix `Tree-5` |
| **埋め込み層 (`token_embd`)** | Direct RAM ミラー常駐（**Head 推論時 SSD読込 `0 B`**） | NVMe `O_DIRECT` ＋ Flexible RAM キャッシュ（`28.2 MiB`） |
| **接続方法** | 家庭内 **1GbE 有線LAN** に繋ぐだけ（特殊ケーブル不要） | PS5 1台のみ（LAN経由でPCからAPI接続） |
| **通常会話・技術解説** | **`34.7 〜 39.1 tok/s`**（3種平均 **`37.6 tok/s`**） | **`25.1 〜 29.8 tok/s`** |
| **コーディング / OpenCode** | **`36.3 〜 53.8 tok/s`** | **`25.0 〜 47.8 tok/s`** |

---

### 1. メイン構成：PS5 × 2台 Full 4.25-bit 分散推論（`128K` コンテキスト）

30Bモデルを実用精度の高い **`4.25-bit`（`IQ4_XS`）** に保つには、モデル重みだけで **`13.12 GiB`**、さらに公式の5層先読みモデル `DFlash-2` に **`1.80 GiB`** が必要となり、16GBのPS5 1台には物理的に収まりません。

そこで2台のPS5を家庭内の **1GbE 有線LANスイッチ／ルーター** に接続し、前半28層と後半24層を分割常駐させることで、**2〜3bit量子化による精度低下を完全に排除しながら、1台構成を大きく上回る `35〜50+ tok/s` の応答速度と `128K` コンテキスト**を実現しています。

#### 2台の役割分担とメモリ配置

| ノード | 役割 | GDDR6 Direct RAM 常駐データ | 稼働時の空きメモリ余裕 |
| --- | --- | --- | --- |
| **PS5 #1（Head）** | OpenAI API窓口（`:8088`）<br>＋ **前半 28層**（Layer `0–27`） | ・前半28層 **`IQ4_XS`** 重み（`6.70 GiB`）<br>・`token_embd` 全行RAMミラー（`1.33 GiB` / SSD読込 `0 B`）<br>・前半28層 `128K` KVキャッシュ ＋ Prefixキャッシュ | Direct: **`2,185 MiB`**<br>Flexible: **`421 MiB`** |
| **PS5 #2（Tail）** | 内部RPC（`:8089`）<br>＋ **後半 24層**（Layer `28–51`）<br>＋ **5層 `DFlash-2` 先読み** | ・後半24層＋`output.weight` **`IQ4_XS`** 重み（`6.41 GiB`）<br>・公式 **5層 `DFlash-2`** ドラフトモデル（`1.80 GiB`）<br>・頻出 `token_embd` RAMミラー（`0.89 GiB` / ヒット率 `97.4%`）<br>・後半24層 `128K` KVキャッシュ | Direct: **`1,188 MiB`**<br>Flexible: **`392 MiB`** |

#### 高速化を支える4つの仕組み

1. **RDNA 2 Wave64 専用シェーダ（`_c1〜_c6`）＆ `1 KiB` LDS 2ニブル辞書展開**
   * 起動時に全重みをWave64メモリアクセスに最適化した `SOA4` タイルへインプレース転置し、Prefill GEMM から多列検算（`_c2〜_c6`）まで `IQ4_XS` の非線形4bit展開をチップ内共有メモリ（LDS）上の2ニブル辞書引き（`f16vec2`）と128-bit `uvec4` バースト読込で実行します。1台あたり実効 **`~365 GB/s`** の帯域を引き出し、未キャッシュ Prefill **`272.7 tok/s`**、先読みなしの純粋4.25-bit速度自体も **`25.71 tok/s`** を達成しています。
2. **単一サブミット融合 5層 `DFlash-2` ＆ 3分岐 `Dynamic CTree-6` ＋ `Suffix Fast-Fire`**
   * PS5 #2（Tail）上の5層 `DFlash-2` は KV 注入と 5層ドラフト推論・`16×16` コードブック遷移スコア計算を単一 Vulkan コマンドバッファ（合計 **`~8.0 ms`**、Tail 側特徴量Tapも GPU 直接 DMA コピー）へ融合。3系列（`Branch A/B/C`）対応の **Dynamic `CTree-6`** と、6トークン以上の一致時に `DFlash-2` 到着を待たず即時 `_c6` 検算を発火する **`Suffix Fast-Fire`** を組み合わせ、出力一致性を保ったまま生成を加速します。
3. **GPU直接パッキング ＆ 1GbE LAN の通信遅延を隠蔽する3系統ストリーム圧縮**
   * PS5 #1 → #2 への往路は最終層 `ps5_glim_pnp.comp` 内で GPU が直接中間表現を `Q16_0`（`-46.9%`）・特徴量Tapを列インターリーブ `Q4_0`（`-47.1%`）へ量子化パック（CPU量子化ゼロ・UMA読戻し `-76%`）して送信。復路は確定トークン＋次ステップのドラフト木のみをわずか **`24 Byte`（`Q4T2`、`-99.4%` 圧縮）** で先行返送（Early Flush）します。
4. **埋め込み完全RAMミラー ＆ 128K Prefix KVキャッシュ再利用**
   * PS5 #1 の空きDirect RAMに `1.33 GiB` の入力埋め込み（`token_embd.weight`）を丸ごとミラー常駐させてSSDアクセスをゼロ化。さらに両機のDirect RAM上に共通プレフィックスKVキャッシュを保持し、OpenCodeの巨大なシステムプロンプト＋20ツール定義も **`0.70〜1.14 秒`** で即座に再利用します。

---

### 2. 単体構成：PS5 × 1台 2-bit ハイブリッド常駐（`64K` コンテキスト）

PS5 1台のみで完結させたい場合は、**単体 Profile B（`profile_b_resident`）** を使用します。SSD使用量を約 `10 GiB` 以内に抑えながら、推論中のSSDからの重みストリーミング待ちをゼロ（`0 B/token`）にした構成です。

#### 1台構成の量子化・メモリ設計（総パッケージ容量 `9.28 GiB`）

| コンポーネント | 量子化形式 | 容量 | 配置先 |
| --- | :---: | :---: | --- |
| **13 Global Full-Attention 層**（長文検索・指示追従の要） | **`IQ4_XS`** (`4.25 bit`) | `561.1 MiB` | GDDR6 Direct RAM（5バンク分割） |
| **39 Sliding-Window Attention 層**（`W = 2048`） | **`IQ3_XXS`** (`3.06 bit`) | `1,213.0 MiB` | GDDR6 Direct RAM |
| **前後端 8 Edge FFN 層**（`l = 0..3, 48..51`） | **`IQ2_S` / `IQ3_XXS`** | `1,037.8 MiB` | GDDR6 Direct RAM |
| **中間 44 Middle FFN 層**（`l = 4..47`, Unsloth `imatrix` 適用） | **`IQ2_XS`** (`2.31 bit`) | `4,836.3 MiB` | GDDR6 Direct RAM |
| **出力層 `output.weight` ＋ 全 RMSNorm / QK-Norm** | **`IQ3_XXS` / `F32`** | `496.3 MiB` | GDDR6 Direct RAM |
| **1層 蒸留ドラフトヘッド `GlimmerEagle1L`**（先読み用） | **`IQ3_XXS` / `IQ2_XS`** | `132.9 MiB` | GDDR6 Direct RAM（`1.1〜1.3 ms/step`） |
| **非対称 3:1 ISWA `64K` KVキャッシュ**（`K=Q8_0, V=Q4_0`） | **`Q8_0` / `Q4_0`** | `377.6 MiB` | GDDR6 Direct RAM |
| **入力埋め込み `token_embd.weight`**（`[6656, 202048]`） | **`Q8_0`** | `1,330.8 MiB` | NVMe `O_DIRECT` ＋ `28.2 MiB` Flexible RAMキャッシュ |

* **空きメモリの安全確保**：64Kコンテキスト稼働時も Direct RAM 空き **`1,149 MiB`**（下限 `1,024 MiB` 以上）・Flexible RAM 空き **`394 MiB`**（下限 `264 MiB` 以上）を維持します。
* **軽量ハイブリッド先読み**：VRAM消費ゼロのセッション横断 `Suffix Automaton`（`Tree-5`）と、5層 `DFlash-2` から1層へHASS自己回帰蒸留した `GlimmerEagle1L`（`132.9 MiB`）を組み合わせて単体での生成速度を引き上げています。

---

### 3. 実機ベンチマーク比較（2台構成 / 1台構成・同一粒度）

すべて PlayStation 5 実機（Title `PPSA99195`, `:8088`, `temperature = 0.0`）での計測値です。詳細な計測レシートは [`docs/qualification-dual-ps5-iq4xs.json`](docs/qualification-dual-ps5-iq4xs.json)（2台構成）および [`docs/qualification-profile-b-resident.json`](docs/qualification-profile-b-resident.json)（1台構成）に収録されています。

#### 【2台構成】PS5 × 2台 Full 4.25-bit（`IQ4_XS` · `128K` コンテキスト · 5層 `DFlash-2`）

| 計測項目 | 実測パフォーマンス | 計測条件・内訳 |
| --- | :---: | --- |
| **1. モデル起動・VRAMロード時間** | **Head `8.36 秒` / Tail `8.06 秒`** | 合計 `13.12 GiB` 重み（全層 `IQ4_XS`）＋ `1.80 GiB` 5層 `DFlash-2` 常駐 |
| **2. 稼働時 空きメモリ余裕** | **Head `2,185 MiB` / Tail `1,188 MiB`** | Direct RAM 空き（Flexible 空き: Head `421 MiB` / Tail `392 MiB`） |
| **3. 未キャッシュ Prompt Prefill** | **`272.7 tok/s`** | OpenCode 20ツール初期プロンプト（`2,921 tok` を `10.71 秒` で処理） |
| **4. 日本語 技術解説（連続生成）** | **`39.05 tok/s`** | SSE ストリーミング（クライアント実測 `39.14 tok/s`、`256 tok`、TTFT `1.48 秒`） |
| **5. 英語 技術解説（連続生成）** | **`34.68 〜 37.36 tok/s`** | SSE 長文解説 `33.91〜34.68 tok/s`（`256 tok`）／ 技術要点整理 `37.36 tok/s`（`128 tok`） |
| **6. C++20 実装 / JSON コード生成** | **`36.30 〜 39.69 tok/s`**（JSON **`53.78 tok/s`**） | C++20 実装 `256〜1,536 tok` `36.30〜39.69 tok/s` ／ 構造化JSON生成 `53.78 tok/s` |
| **7. 非投機ベースライン（先読みOFF）** | **`25.71 tok/s`** | 純粋 4.25-bit GPU速度（Suffixのみ `28.26 tok/s` → DFlash-2併用 `37.4〜41.0 tok/s`） |
| **8. OpenCode エージェント実運用** | **TTFT `0.70 秒` ・ `41.00 tok/s`** | 5ワークスペース切替復帰（`2,880 tok` Direct-RAM復元 `32.4 ms`、初回 `32.06 tok/s`） |

#### 【1台構成】PS5 × 1台 2-bit ハイブリッド（`Profile B` · `64K` コンテキスト · 1層 `Eagle1L`）

| 計測項目 | 実測パフォーマンス | 計測条件・内訳 |
| --- | :---: | --- |
| **1. モデル起動・VRAMロード時間** | **`10.30 秒`**（転置 `0.60 秒`） | `7.95 GiB` 重み（5バンク常駐）＋ `132.9 MiB` 1層 `GlimmerEagle1L` 常駐 |
| **2. 稼働時 空きメモリ余裕** | **`1,149 MiB`** | Direct RAM 実効空き（Flexible 空き: `394 MiB`、OS安全下限 `1,024 / 264 MiB` 厳守） |
| **3. 未キャッシュ Prompt Prefill** | **`164.7 〜 139.5 tok/s`** | `1.4K tok` 時 `164.7 tok/s` ／ `10.2K tok` 時 `152.5 tok/s` ／ `21.2K tok` 時 `139.5 tok/s` |
| **4. 日本語 技術解説（連続生成）** | **`29.84 tok/s`**（2ターン目 **`27.09 tok/s`**） | SSE ストリーミング（Turn 1 `320 tok` ／ Turn 2 連続会話） |
| **5. 英語 技術解説（連続生成）** | **`25.07 tok/s`** | SSE ストリーミング（`640 tok` 長文連続生成 `24.90〜25.07 tok/s`） |
| **6. C++ / 推論実装 / JSON コード生成** | **`27.37 tok/s`**（JSON **`47.79 tok/s`**） | `to=self` 推論実装 `896 tok` `27.37 tok/s` ／ JSON編集 `47.79 tok/s`（ピーク `58.8 tok/s`） |
| **7. 非投機ベースライン（先読みOFF）** | **`24.31 〜 24.38 tok/s`** | 純粋 2-bit Hybrid GPU速度（Suffixのみ `25.15 tok/s` → Eagle1L併用 `25.7〜29.8 tok/s`） |
| **8. OpenCode エージェント実運用** | **TTFT `0.64 秒` ・ `29.57 tok/s`** | `21.9K tok` 長文セッション継続（`0.13 ms` Live-KV再利用、初回自由会話 `25.0〜26.3 tok/s`） |

---

### 4. OpenCode / OpenAI互換API からの接続方法

PS5（2台構成の場合は **PS5 #1 Head**）の `:8088/v1` に対して、標準の OpenAI Chat Completions API（ストリーミングSSE・`reasoning_content` 分離・ATEM/GBNF `tool_calls`・`temperature` / `top_p` / `top_k` / `repeat_penalty`・反復ループ自動脱出対応）で接続できます。

PC版 **OpenCode**（`~/.config/opencode/opencode.jsonc`）の設定例：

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
> 1台構成（`64K`）で使う場合は `"limit": { "context": 65536, "output": 16384 }` に設定してください。詳しいビルド・量子化・ステージング手順は [`docs/getting-started.md`](docs/getting-started.md) を参照してください。

---

### 5. オフライン検証・ディレクトリ構成・ライセンス

ホストPC上でPS5実機通信を一切行わずに全9スイート（44テスト：契約・量子化設計・SPIR-Vシェーダ検証・ATEM/GBNF・Dual-PS5圧縮RPCプロトコル）を一括検証できます：

```bash
python3 -B -m unittest discover -s tests -v
```

* [`config/`](config/) — アプリ設定（`PPSA99195`, `:8088`）、フェイルセーフ開発ポリシー（`development.json`）、モデル構造定義
* [`docs/`](docs/README.md) — [セットアップ手順](docs/getting-started.md)、[アーキテクチャ詳細](docs/architecture.md)、[API仕様](docs/application.md)、[ステータス](docs/project-status.md)、実機計測JSONレシート
* [`native/`](native/) — PS5 OpenAI HTTP/SSE サーバー、Dual-PS5 `:8089` 圧縮パイプライン、Direct-Vulkan 5層 `DFlash-2` / 1層 `Eagle1L`、RDNA 2 Wave64 カスタム SPIR-V シェーダ群、静的 RADV Vulkan ドライバ統合
* [`patches/`](patches/) — `llama.cpp` `inkling2` トークナイザ ＆ Prefill最終層クロップ、`O_DIRECT` I/O、GGML Vulkan パッチ
* [`tools/`](tools/) & [`tests/`](tests/) — モデル取得・量子化パッカー、署名済み SELF ビルダ、`/app0/glimmer15-runtime` ステージャ、オフライン検証テストスイート
* [`web/`](web/) — ブラウザ用リアルタイムテレメトリUI

**継承プロジェクト・ライセンス**：
[`akiba-tokyo-jp/PS5-Vulkan-Inference`](https://github.com/akiba-tokyo-jp/PS5-Vulkan-Inference)・[`PS5-Qwen4`](https://github.com/akiba-tokyo-jp/PS5-Qwen4)・[`PS5-Qwen-Flash-Next`](https://github.com/akiba-tokyo-jp/PS5-Qwen-Flash-Next) の検証済みPS5 Vulkan/RADV基盤上に構築されています。本プロジェクト作成コードは [MIT License](LICENSE)、`Muse-Glimmer-1.5-30B` 重みは Apache-2.0 です（詳細は [`docs/dependencies-and-licenses.md`](docs/dependencies-and-licenses.md)）。モデル重み・SDK・バイナリは含まれません。Sony Interactive Entertainment および Meta とは無関係の非公式コミュニティ研究プロジェクトです。

---

## English

Native **PlayStation 5** inference runtime and standalone headless **OpenAI-compatible HTTP/SSE & ATEM/GBNF Tool-Calling Agent server** (`Title PPSA99195`, default port `8088`) for the 52-layer, 30B-parameter dense Transformer **Muse-Glimmer-1.5-30B** (`meta-models/Muse-Glimmer-1.5-30B`, Apache-2.0).

All inference executes natively on PS5's unified GDDR6 memory (`448 GB/s`) and RDNA 2 GPU (`gfx1013`) with **zero PC GPU usage**, allowing coding agents like **OpenCode** or any OpenAI client on your PC to connect over LAN.

### Configuration Overview (Dual-PS5 vs. Single-PS5)

This repository supports two clean configurations from the same codebase:
1. **Dual-PS5 Full 4.25-Bit (`IQ4_XS`, Main / Recommended)** — Splits all 52 layers across two PS5 consoles over standard home `1GbE` wired LAN with zero low-bit quantization loss, `128K` context, and the official 5-layer `DFlash-2` block-diffusion drafter.
2. **Single-PS5 2-Bit Hybrid (`Profile B`, Standalone)** — Fits all 52 layers permanently inside a single PS5's 16 GB GDDR6 memory (`0 B/token` runtime SSD weight streaming) with a `64K` context window and a distilled 1-layer `GlimmerEagle1L` draft head.

| Feature | **Dual-PS5 Configuration (Main / Recommended)** | **Single-PS5 Configuration (Standalone)** |
| --- | --- | --- |
| **Design Goal** | Lossless **Full 4.25-bit** quality & maximum speed across 2 PS5s | Fit all 52 dense layers inside **one 16 GB PS5** under `10 GiB` disk |
| **Total Unified Memory** | **32 GB GDDR6** (`16 GB × 2`) | **16 GB GDDR6** (`16 GB × 1`) |
| **Weight Quantization** | **`IQ4_XS` (`4.25 bpw`)** across all 52 layers + LM Head | `IQ4_XS` / `IQ3_XXS` attention & edges + **`IQ2_XS` / `IQ2_S` (`~2.5 bpw` avg)** mid-FFNs |
| **Context Window** | **`131,072` tokens (`128K`)** | **`65,536` tokens (`64K`)** |
| **Speculative Drafter** | Official **5-Layer `DFlash-2`** (`1.80 GiB`, Dynamic `CTree-6`) + Suffix Fast-Fire | Distilled **1-Layer `GlimmerEagle1L`** (`133 MiB`) + Suffix `Tree-5` |
| **Embeddings (`token_embd`)** | Direct-RAM mirror (**`0 B` Head runtime SSD reads**) | NVMe `O_DIRECT` + `28.2 MiB` Flexible-RAM row cache |
| **Physical Wiring** | Standard home **1GbE wired LAN switch/router** | Single PS5 on LAN |
| **Chat / Technical Prose** | **`34.7 – 39.1 tok/s`** (`37.6 tok/s` 3-workload mean) | **`25.1 – 29.8 tok/s`** |
| **Coding / OpenCode** | **`36.3 – 53.8 tok/s`** | **`25.0 – 47.8 tok/s`** |

---

### 1. Main Architecture: Dual-PS5 Full 4.25-Bit (`IQ4_XS`, `128K` Context)

Keeping all 52 layers of a 30B dense model at **`4.25-bit` (`IQ4_XS`)** requires **`13.12 GiB`** for weights plus **`1.80 GiB`** for the official 5-layer `DFlash-2` draft assistant—exceeding a single 16 GB console. Connecting two PS5 consoles via an ordinary `1GbE` Ethernet switch eliminates 2-bit quantization degradation while doubling sustained generation speed to **`35–50+ tok/s`**.

#### Node Placement & GDDR6 Memory Budget

| Console | Role | GDDR6 Direct-RAM Residency | Live Free Memory Headroom |
| --- | --- | --- | --- |
| **PS5 #1 (Head)** | OpenAI HTTP/SSE (`:8088`)<br>+ **First 28 Layers** (`0–27`) | • Layers `0–27` **`IQ4_XS`** weights (`6.70 GiB`)<br>• Full `token_embd` RAM mirror (`1.33 GiB`, `100%` hit, `0 B` SSD I/O)<br>• 28-layer `128K` ISWA KV cache + Direct-RAM Prefix slots | Direct: **`2,185 MiB`**<br>Flexible: **`421 MiB`** |
| **PS5 #2 (Tail)** | Binary RPC (`:8089`)<br>+ **Last 24 Layers** (`28–51`)<br>+ **5-Layer `DFlash-2`** | • Layers `28–51` + `output.weight` **`IQ4_XS`** (`6.41 GiB`)<br>• Official **5-Layer `DFlash-2`** assistant (`1.80 GiB`)<br>• Frequent-row `token_embd` RAM mirror (`0.89 GiB`, `97.4%` hit)<br>• 24-layer `128K` ISWA KV cache | Direct: **`1,188 MiB`**<br>Flexible: **`392 MiB`** |

#### Four Key Performance Pillars

1. **Wave64 `SOA4` Kernels (`_c1.._c6`) & `1 KiB` LDS 2-Nibble `f16vec2` Lookup**: At startup, all quantized matrices are transposed in-place into Wave64-coalesced `SOA4` tiles (`0 B` extra VRAM). Both batch Prefill GEMM and multi-column verification (`_c2.._c6`) use a `1 KiB` on-chip LDS 2-nibble `f16vec2` lookup table, `uvec4` 128-bit burst weight loads, and cooperative double-buffered activation sharing—reaching **`~365 GB/s` effective bandwidth per PS5**, **`272.7 tok/s` cold prefill**, and **`25.71 tok/s` non-speculative (`M = 1`) 4.25-bit decode**.
2. **Single-Submit Fused 5-Layer `DFlash-2` (`~8.0 ms`), Dynamic `CTree-6` & `Suffix Fast-Fire`**: Tail fuses KV ring injection (with GPU-direct DMA copies of Tail taps `[x_37, x_49]`), all 5 `DFlash-2` layers, lazy-rescan Top-16 reduction, and the GPU `16×16` BF16 pairwise codebook selector into one Vulkan submission (`~8.0 ms`), paired with 3-sequence (`Branch A/B/C`) `Dynamic CTree-6` verification and zero-wait `_c6` `Suffix Fast-Fire` on unambiguous `>= 6`-token matches.
3. **GPU-Direct Wire Packing & 3-Channel `1GbE` Stream Compression**: On Head decode, `ps5_glim_pnp.comp` quantizes and packs boundary activations directly to `Q16_0` (`-46.9%`) and multi-depth taps to column-interleaved `Q4_0` (`-47.1%`) on GPU (`0` CPU quantization loops, `-76%` UMA readback), while Tail flushes a **`24-byte` (`Q4T2`, `-99.4%`)** Top-2 verification & draft-tree packet back to Head before local KV/drafter updates.
4. **Direct-RAM Embedding Mirror & `128K` Prefix KV Reuse**: Eliminates runtime NVMe reads on Head (`100%` RAM hits) and restores multi-thousand-token **OpenCode** system + 20-tool prefixes from Direct RAM in **`32.4 ms`** (`0.70 s` total TTFT across 5 workspaces).

---

### 2. Standalone Architecture: Single-PS5 2-Bit Hybrid (`Profile B`, `64K` Context)

For single-console setups, **Profile B (`profile_b_resident`)** keeps all 52 layers + `output.weight` (`7.95 GiB`) 100% resident in GDDR6 Direct RAM across 5 suballocated Vulkan banks (`< 1.987 GiB` each) within a `9.28 GiB` total model footprint:

| Component | Quantization | Size | PS5 Placement |
| --- | :---: | :---: | --- |
| **13 Global Full-Attention blocks** (`l = 3, 7, ..., 51`) | **`IQ4_XS`** (`4.25 bpw`) | `561.1 MiB` | GDDR6 Direct RAM (5 banks) |
| **39 Sliding-Window Attention blocks** (`W = 2048`) | **`IQ3_XXS`** (`3.06 bpw`) | `1,213.0 MiB` | GDDR6 Direct RAM |
| **8 Edge FFN blocks** (`l = 0..3, 48..51`) | **`IQ2_S` / `IQ3_XXS`** | `1,037.8 MiB` | GDDR6 Direct RAM |
| **44 Middle FFN blocks** (`l = 4..47`, Unsloth `imatrix`) | **`IQ2_XS`** (`2.31 bpw`) | `4,836.3 MiB` | GDDR6 Direct RAM |
| **`output.weight` + RMSNorm / QK-Norm weights** | **`IQ3_XXS` / `F32`** | `496.3 MiB` | GDDR6 Direct RAM |
| **1-Layer HASS-Distilled `GlimmerEagle1L` Drafter** | **`IQ3_XXS` / `IQ2_XS`** | `132.9 MiB` | GDDR6 Direct RAM (`1.1–1.3 ms/step`) |
| **Asymmetric 3:1 ISWA `64K` KV Cache** (`K=Q8_0, V=Q4_0`) | **`Q8_0` / `Q4_0`** | `377.6 MiB` | GDDR6 Direct RAM |
| **`token_embd.weight`** (`[6656, 202048]`, `7,072 B/row`) | **`Q8_0`** | `1,330.8 MiB` | NVMe `O_DIRECT` + `28.2 MiB` Flexible-RAM cache |

---

### 3. Hardware Benchmarks (Matched Granularity: Dual-PS5 vs. Single-PS5)

All measurements were recorded on live PlayStation 5 hardware (`Title PPSA99195`, `:8088`, `temperature = 0.0`). Full sanitized receipts are committed at [`docs/qualification-dual-ps5-iq4xs.json`](docs/qualification-dual-ps5-iq4xs.json) and [`docs/qualification-profile-b-resident.json`](docs/qualification-profile-b-resident.json).

#### [Dual-PS5] Full 4.25-Bit (`IQ4_XS` · `128K` Context · 5-Layer `DFlash-2`)

| Benchmark Category | Measured Performance | Conditions & Breakdown |
| --- | :---: | --- |
| **1. Startup & GDDR6 Model Load** | **Head `8.36 s` / Tail `8.06 s`** | `13.12 GiB` `IQ4_XS` weights + `1.80 GiB` 5-layer `DFlash-2` resident |
| **2. Live Free Memory Headroom** | **Head `2,185 MiB` / Tail `1,188 MiB`** | Free Direct RAM (Free Flexible RAM: Head `421 MiB` / Tail `392 MiB`) |
| **3. Cold Prompt Prefill** | **`272.7 tok/s`** | `2,921`-token 20-tool OpenCode cold prompt (`10.71 s`) |
| **4. Japanese Technical Prose Decode** | **`39.05 tok/s`** | Streaming SSE (`39.14 tok/s` client SSE, `256` generated tokens, `1.48 s` TTFT) |
| **5. English Technical Analysis Decode** | **`34.68 – 37.36 tok/s`** | Long analysis `33.91–34.68 tok/s` (`256` tok) / Architecture summary `37.36 tok/s` (`128` tok) |
| **6. C++20 Coding & Structured JSON** | **`36.30 – 39.69 tok/s`** (JSON **`53.78 tok/s`**) | `256–1,536`-tok C++20 `36.30–39.69 tok/s` / Structured JSON config `53.78 tok/s` |
| **7. Non-Speculative Baseline (`M = 1`)** | **`25.71 tok/s`** | Pure 4.25-bit GPU decode (`28.26 tok/s` Suffix-only -> `37.4–41.0 tok/s` w/ DFlash-2) |
| **8. OpenCode Agent Multi-Turn / Switch** | **`0.70 s` TTFT · `41.00 tok/s`** | 5-workspace switch (`2,880`-tok Direct-RAM restore in `32.4 ms`; cold Turn 1 `32.06 tok/s`) |

#### [Single-PS5] 2-Bit Hybrid (`Profile B` · `64K` Context · 1-Layer `Eagle1L`)

| Benchmark Category | Measured Performance | Conditions & Breakdown |
| --- | :---: | --- |
| **1. Startup & GDDR6 Model Load** | **`10.30 s`** (`+0.60 s` `SOA4` transpose) | `7.95 GiB` 5-bank weights + `132.9 MiB` 1-layer `GlimmerEagle1L` resident |
| **2. Live Free Memory Headroom** | **`1,149 MiB`** | Effective free Direct RAM (`394 MiB` free Flexible RAM; floors `>= 1,024 / 264 MiB`) |
| **3. Cold Prompt Prefill** | **`164.7 – 139.5 tok/s`** | `164.7 tok/s` at `1.4K` / `152.5 tok/s` at `10.2K` / `139.5 tok/s` at `21.2K` tokens |
| **4. Japanese Technical Prose Decode** | **`29.84 tok/s`** (Turn 2 **`27.09 tok/s`**) | Streaming SSE (Turn 1 `320` tokens / Turn 2 multi-turn continuation) |
| **5. English Technical Analysis Decode** | **`25.07 tok/s`** | Streaming SSE (`640`-token sustained generation: `24.90–25.07 tok/s`) |
| **6. C++ / Reasoning & Structured JSON** | **`27.37 tok/s`** (JSON **`47.79 tok/s`**) | `896`-tok `to=self` reasoning `27.37 tok/s` / JSON patch `47.79 tok/s` (`58.8 tok/s` peak) |
| **7. Non-Speculative Baseline (`M = 1`)** | **`24.31 – 24.38 tok/s`** | Pure 2-bit Hybrid GPU decode (`25.15 tok/s` Suffix-only -> `25.7–29.8 tok/s` w/ Eagle1L) |
| **8. OpenCode Agent Multi-Turn / Switch** | **`0.64 s` TTFT · `29.57 tok/s`** | `21.9K`-tok session continuation (`0.13 ms` Live-KV trim; cold chat `25.0–26.3 tok/s`) |

---

### 4. Offline Verification, Documentation & License

Run all 9 offline host test suites (`44` tests, zero PS5 traffic):

```bash
python3 -B -m unittest discover -s tests -v
```

See the [Documentation Index](docs/README.md), [Getting Started Guide](docs/getting-started.md), [Architecture Reference](docs/architecture.md), [OpenAI & ATEM API Reference](docs/application.md), and [Project Status](docs/project-status.md). Committed console flags in [`config/development.json`](config/development.json) remain disabled (`false`), and automated CI / GitHub Actions remain disabled.

Project-authored code is [MIT licensed](LICENSE); `meta-models/Muse-Glimmer-1.5-30B` weights are Apache-2.0 (see [`docs/dependencies-and-licenses.md`](docs/dependencies-and-licenses.md)). Model weights, SDKs, and binaries are not bundled. Unofficial community research project, unaffiliated with Sony Interactive Entertainment or Meta.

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
| **先読み（投機デコード）** | 公式 **5層 `DFlash-2`**（`1.80 GiB`・Sequoia `CTree-4/6`）＋ **Head 28層オーバーラップ先読み（的中率 `68.3%` / 連鎖 `89.2%`）** ＋ Suffix Fast-Fire（**`temp > 0` ＆ GBNF `60.1 tok/s` 完全ロスレス**） | 蒸留 **1層 `GlimmerEagle1L`**（`133 MiB`）＋ Suffix `Tree-5` |
| **埋め込み層 (`token_embd`)** | Direct RAM ミラー常駐（**Head 推論時 SSD読込 `0 B`**） | NVMe `O_DIRECT` ＋ Flexible RAM キャッシュ（`28.2 MiB`） |
| **接続方法** | 家庭内 **1GbE 有線LAN** に繋ぐだけ（特殊ケーブル不要） | PS5 1台のみ（LAN経由でPCからAPI接続） |
| **通常会話・技術解説** | **`35.2 〜 40.7 tok/s`**（4種会話平均 **`37.35 tok/s`**、`temp = 0.6` 時も **`32.3 〜 43.8 tok/s`**） | **`25.1 〜 29.8 tok/s`** |
| **コーディング / OpenCode / GBNF** | **`41.6 〜 60.1 tok/s`**（**6種総合平均 `40.91 tok/s`**・コード平均 **`48.04 tok/s`**・GBNF **`60.1 tok/s`**・`13K` Turn 2 **`0.44 秒` / `46.7 tok/s`**） | **`25.0 〜 47.8 tok/s`** |

---

### 1. メイン構成：PS5 × 2台 Full 4.25-bit 分散推論（`128K` コンテキスト）

30Bモデルを実用精度の高い **`4.25-bit`（`IQ4_XS`）** に保つには、モデル重みだけで **`13.12 GiB`**、さらに公式の5層先読みモデル `DFlash-2` に **`1.80 GiB`** が必要となり、16GBのPS5 1台には物理的に収まりません。

そこで2台のPS5を家庭内の **1GbE 有線LANスイッチ／ルーター** に接続し、前半28層と後半24層を分割常駐させることで、**2〜3bit量子化による精度低下を完全に排除しながら、1台構成を大きく上回る `35〜50+ tok/s` の応答速度と `128K` コンテキスト**を実現しています。

#### 2台の役割分担とメモリ配置

| ノード | 役割 | GDDR6 Direct RAM 常駐データ | 稼働時の空きメモリ余裕 |
| --- | --- | --- | --- |
| **PS5 #1（Head）** | OpenAI API窓口（`:8088`）<br>＋ **前半 28層**（Layer `0–27`） | ・前半28層 **`IQ4_XS`** 重み（`6.70 GiB`）<br>・`token_embd` 全行RAMミラー（`1.33 GiB` / SSD読込 `0 B`）<br>・前半28層 `128K` KVキャッシュ ＋ 32スロット（`8 GiB`）NVMe SSD Prefixキャッシュ | Direct: **`2,264 〜 3,660 MiB`**<br>Flexible: **`420 MiB`** |
| **PS5 #2（Tail）** | 内部RPC（`:8089`）<br>＋ **後半 24層**（Layer `28–51`）<br>＋ **5層 `DFlash-2` 先読み** | ・後半24層＋`output.weight` **`IQ4_XS`** 重み（`6.41 GiB`）<br>・公式 **5層 `DFlash-2`** ドラフトモデル（`1.80 GiB`）<br>・頻出 `token_embd` RAMミラー（`0.89 GiB` / ヒット率 `97.4%`）<br>・後半24層 `128K` KV ＋ 32スロット NVMe SSD＆`2,048 tok` `DFlash-2` KVキャッシュ | Direct: **`1,313 〜 2,209 MiB`**<br>Flexible: **`332 〜 420 MiB`** |

#### 高速化を支える4つの仕組み

1. **RDNA 2 Wave64 専用シェーダ（高速 `_c1` デフォルト・`N_CP=2` `_c4` 2-WG/WGP・協調 `multi_c4`）＆ `1 KiB` LDS 2ニブル辞書展開**
   * 起動時に全重みをWave64メモリアクセスに最適化した `SOA4` タイルへインプレース転置し、Prefill GEMM・`DFlash-2` 短縮語彙ヘッドから単列高速 `_c1`（デフォルト有効、`"ps5_strict_determinism": true` 指定で `_c2` 統一検算へ切替可能）および多列検算（`_c2〜_c6`・`7〜16` 列協調 `multi_c4`）まで `IQ4_XS` の非線形4bit展開をLDS上の2ニブル辞書引き（`f16vec2`）と128-bit `uvec4` バースト読込で実行します。1台あたり実効 **`~365 GB/s`** の帯域を引き出し、先読みなしの純粋4.25-bit速度自体も **`26.50〜26.55 tok/s`** を達成しています。
2. **対称アイドル先読み（Head 28層 Speculative Pipeline Prefetch ＋ Tail アイドル Pass-B）・`Q4AM` Top-3 `Aged-LFU` 短縮語彙・Sequoia `CTree-4/6` 5層 `DFlash-2` ＆ 2段階 `Q4SK` 完全ロスレス木棄却**
   * PS5 #1（Head）が前半28層を計算している `~25.5 ms` のTail GPU空き時間に4列継続 Pass-B（`~6.8 ms`）を裏実行して24Bヒントを先行配信し、逆にTailが後半24層＋LMH＋`DFlash-2` を計算している `~20 ms` のHead GPU空き時間に **Head本体の実28層 `IQ4_XS` トランクを `3〜4` 列先行実行（追加VRAM `0 B`・全体的中率 `68.3%`・連続チェイン的中率 `89.2%`）** することで、的中ステップのHead 28層待ち時間を `0.00 ms` へ隠蔽します。`Q4AM` Top-3事前シード `4,096` 動的 `Aged-LFU` 短縮語彙（49K短縮語彙LMH `0.7 ms`）と `B=4, mv=3`（`_c4`）基底＋連続チェイン時の動的拡張により、**会話＋コーディング6種総合平均 `40.91 tok/s`（4種会話平均 `37.35 tok/s`・コーディング平均 `48.04 tok/s`・公式3種Qual平均 `40.06 tok/s`）** を達成。さらに **`Q4SK` 短縮サンプリングパケット（`6,224 B`/列、通信量 `-99.23%`）** とインバンド `FCOL` 全語彙フォールバックにより、**`temperature = 0.6` 時も総合平均 `36.6〜40.3 tok/s`（JSON `50.25 tok/s`）**、厳格な GBNF 制約下でも **`tool_choice="required"` `60.08 tok/s`（`2.50倍`）・`response_format: json_schema` `41.79 tok/s`（`1.73倍`、完全一致）** を達成しています。
3. **Prefill `128`-Q FlashAttention・GPU直接パッキング ＆ 検証済みSplitスタンプ高速起動（`-90.9%`）**
   * PS5 #1 → #2 への往路は `kPrefillFaChunkQ = 128` タイル化（`5K〜13K` Prefill **`271.3〜279.5 tok/s`**）と `ps5_glim_pnp.comp` GPU直接 `Q16_0` / `Q4_0` パック（Head CPU量子化ゼロ・UMA読戻し `-76.2%`）、両端 `64/128-tok` パイプラインチャンクで両GPUを並列稼働。さらに GGUF Split の `SHA-256` 検証スタンプキャッシュにより、**PS5起動から `/health` Ready までの時間を `142秒 → Head 12.96秒 / Tail 14.21秒`（約11倍高速化）** に短縮しています。
4. **Head/Tail 対称32スロット（`8 GiB`）NVMe SSD ＋ `2,048 tok` `DFlash-2` KV完全同期 ＆ `s1` / `auto` 思考ルーティング**
   * PS5 #1 の `1.33 GiB` `token_embd` RAMミラーで推論時SSD読込をゼロ化し、Head・Tail 双方の **32スロット（`8 GiB`）`Aged-LFU` NVMe SSD Prefixキャッシュ**（`64K〜128K` 用 `640 MiB` Flexible RAM フォールバック対応）と **`2,048 tok` 5層 `DFlash-2` KVスナップショット** を完全同期。**`13.2K tok` Turn 2 追撃は Prefill `0.44秒`（`46.7 tok/s`）**、`5.5K tok` ワークスペース切替も **`0.58秒`（`52.2 tok/s`）** で即応し、`"enable_thinking": false` や `"reasoning_effort": "auto"` 指定時は初回可視トークン到達（Visible TTFT）を **`3.57秒 → 1.20秒`（`2.98倍`高速）** へ短縮します。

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
| **1. モデル起動・Ready到達時間** | **Head `12.96 秒` / Tail `14.21 秒`** | 検証スタンプ適用後の総起動時間（`-90.9%`、VRAMロード単体 Head `8.38 秒` / Tail `7.98 秒`） |
| **2. 稼働時 空きメモリ余裕** | **Head `2,264〜3,660 MiB` / Tail `1,313〜2,209 MiB`** | Direct RAM 空き（待機〜多WSキャッシュ保持時、Flexible 空き: Head `420 MiB` / Tail `332〜420 MiB`） |
| **3. 未キャッシュ Prompt Prefill** | **`271.3 〜 279.5 tok/s`** | `5K〜13.1K tok` 長文初期プロンプト（短文 Raw TTFT `1.06〜1.16 秒`、思考省略 Visible TTFT **`1.04〜1.23 秒`**） |
| **4. 日本語 通常会話・技術解説** | **`35.22 〜 40.74 tok/s`** | SSE ストリーミング（Qual `37.39`・技術解説 `39.42〜40.74 tok/s`、`temp = 0.6` 時 **`32.3〜43.8 tok/s`**） |
| **5. 英語 通常会話・技術解説** | **`35.52 〜 40.29 tok/s`** | SSE 技術解説 **`39.23〜39.40 tok/s`**（Qual `39.40`、`reasoning_effort="none"` 時 `40.29 tok/s`） |
| **6. C++20 / JSON / GBNF ツール生成** | **`41.59 〜 45.99 tok/s`**（JSON **`52.65 tok/s`** / GBNF **`60.08 tok/s`**） | C++20 **`43.38〜43.43 tok/s`**・2ターン連続 **`41.77 / 41.59 tok/s`**／ `tool_choice="required"` **`60.08 tok/s`**・`json_schema` **`41.79 tok/s`** |
| **7. 非投機ベースライン（先読みOFF）** | **`25.75 〜 26.55 tok/s`** | 純粋 4.25-bit GPU速度（Suffixのみ `28.79〜32.59 tok/s`、`strict_determinism` 時 `96/96` 完全一致） |
| **8. OpenCode 長文継続 / WS切替** | **TTFT `0.44 〜 0.78 秒` ・ `40.6 〜 54.6 tok/s`** | `13.2K` Turn 2 Live-KV **`0.44 秒`（`46.68 tok/s`）**／ `5.5K` WS復帰 **`0.58 秒`（`52.23 tok/s`）**／ 32スロットSSD同期 |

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

ホストPC上でPS5実機通信を一切行わずに全9スイート（46テスト：契約・量子化設計・SPIR-Vシェーダ検証・ATEM/`json_schema` GBNF・Dual-PS5 `Q4AM`/`Q4SK`/`FCOL` 圧縮RPCプロトコル）を一括検証できます：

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
| **Speculative Drafter** | Official **5-Layer `DFlash-2`** (`1.80 GiB`, Sequoia `CTree-4/6`) + **Head 28L Pipeline Prefetch (`68.3%` hit / `89.2%` chain)** + Suffix Fast-Fire (**Lossless `temp > 0` & `60.1 tok/s` GBNF**) | Distilled **1-Layer `GlimmerEagle1L`** (`133 MiB`) + Suffix `Tree-5` |
| **Embeddings (`token_embd`)** | Direct-RAM mirror (**`0 B` Head runtime SSD reads**) | NVMe `O_DIRECT` + `28.2 MiB` Flexible-RAM row cache |
| **Physical Wiring** | Standard home **1GbE wired LAN switch/router** | Single PS5 on LAN |
| **Chat / Technical Prose** | **`35.2 – 40.7 tok/s`** (**`37.35 tok/s`** 4-chat mean; `32.3 – 43.8 tok/s` at `temp = 0.6`) | **`25.1 – 29.8 tok/s`** |
| **Coding / OpenCode / GBNF** | **`41.6 – 60.1 tok/s`** (**`40.91 tok/s` 6-workload mean**; **`48.04 tok/s`** code mean; `60.1 tok/s` GBNF; `0.44 s` `13K` Turn 2) | **`25.0 – 47.8 tok/s`** |

---

### 1. Main Architecture: Dual-PS5 Full 4.25-Bit (`IQ4_XS`, `128K` Context)

Keeping all 52 layers of a 30B dense model at **`4.25-bit` (`IQ4_XS`)** requires **`13.12 GiB`** for weights plus **`1.80 GiB`** for the official 5-layer `DFlash-2` draft assistant—exceeding a single 16 GB console. Connecting two PS5 consoles via an ordinary `1GbE` Ethernet switch eliminates 2-bit quantization degradation while doubling sustained generation speed to **`35–50+ tok/s`**.

#### Node Placement & GDDR6 Memory Budget

| Console | Role | GDDR6 Direct-RAM Residency | Live Free Memory Headroom |
| --- | --- | --- | --- |
| **PS5 #1 (Head)** | OpenAI HTTP/SSE (`:8088`)<br>+ **First 28 Layers** (`0–27`) | • Layers `0–27` **`IQ4_XS`** weights (`6.70 GiB`)<br>• Full `token_embd` RAM mirror (`1.33 GiB`, `100%` hit, `0 B` SSD I/O)<br>• 28-layer `128K` ISWA KV cache + 32-slot (`8 GiB`) NVMe SSD Prefix store | Direct: **`2,264 – 3,660 MiB`**<br>Flexible: **`420 MiB`** |
| **PS5 #2 (Tail)** | Binary RPC (`:8089`)<br>+ **Last 24 Layers** (`28–51`)<br>+ **5-Layer `DFlash-2`** | • Layers `28–51` + `output.weight` **`IQ4_XS`** (`6.41 GiB`)<br>• Official **5-Layer `DFlash-2`** assistant (`1.80 GiB`)<br>• Frequent-row `token_embd` RAM mirror (`0.89 GiB`, `97.4%` hit)<br>• 24-layer `128K` KV + 32-slot NVMe SSD & `2,048`-tok `DFlash-2` KV store | Direct: **`1,313 – 2,209 MiB`**<br>Flexible: **`332 – 420 MiB`** |

#### Four Key Performance Pillars

1. **Wave64 `SOA4` Kernels (Fast `_c1` Default, `N_CP=2` `_c4` 2-WG/WGP & Cooperative `multi_c4`) + `1 KiB` LDS 2-Nibble `f16vec2` Lookup**: At startup, all quantized matrices are transposed in-place into Wave64-coalesced `SOA4` tiles (`0 B` extra VRAM). Batch Prefill GEMM, `DFlash-2` shortlist LM Head, fast single-column `_c1` (`ps5_strict_determinism = false` default, with per-request `"ps5_strict_determinism": true` opt-in), and multi-column verification (`_c2.._c6` + `7..16`-col cooperative `multi_c4`) use a `1 KiB` on-chip LDS 2-nibble `f16vec2` lookup table and `uvec4` 128-bit burst weight loads—reaching **`26.50–26.55 tok/s` non-speculative (`M = 1`) 4.25-bit decode**.
2. **Symmetric Head 28L Speculative Pipeline Prefetch (`68.3%` Hit / `89.2%` Chain), `Q4AM`-Preseeded `Aged-LFU` Shortlist, Sequoia `CTree-4/6` 5-Layer `DFlash-2` & Lossless `temp > 0` / GBNF Tree Rejection**: Eliminates reciprocal GPU pipeline bubbles at `0 B` extra VRAM—running a `~6.8 ms` 4-column Pass-B continuation inside Tail's `25.5 ms` idle window (`DualPrefetchHintPayload`) while running Head's real 28-layer `IQ4_XS` trunk on streak-gated `3..4`-column continuations during Tail's `20 ms` execution window (`68.3%` hit rate, `89.2%` chained hit rate, `0.00 ms` Head wait on hit). Paired with `Q4AM` top-3 `Aged-LFU` shortlist pre-seeding (`0.7 ms` 49K shortlist LMH), fused single-submit `DFlash-2` (`B=4` `_c4` base + dynamic `B=8` on-hit chain), and **`6,224-byte` `Q4SK` packets (`-99.23%` LAN traffic)** + in-band `FCOL` fallback, it achieves **`40.91 tok/s` 6-workload mean** (`37.35 tok/s` 4-chat mean, **`48.04 tok/s` coding mean**, `40.06 tok/s` 3-workload Qual mean), **`36.6–40.3 tok/s` mean at `temperature = 0.6`** (`50.25 tok/s` JSON), **`60.08 tok/s` (`2.50x`) under strict `tool_choice="required"` GBNF**, and **`41.79 tok/s` (`1.73x`, bit-exact) under OpenAI `response_format: json_schema`**.
3. **`128`-Q Tiled Prefill FA, Full-Path GPU Wire Packing & Verified-Split Fast Boot (`-90.9%`)**: Combines `kPrefillFaChunkQ = 128` FlashAttention tiling (`5K–13.1K` cold prefill **`271.3–279.5 tok/s`**), GPU-direct `Q16_0` / `Q4_0` boundary packing in `ps5_glim_pnp.comp` (`0` Head CPU quantization, `-76.2%` UMA readback), two-ended `64/128`-token pipeline kickoff/drain, and tamper-evident GGUF split SHA-256 stamp caching—cutting console boot-to-ready time from **`142 s -> 12.96 s` (Head) / `14.21 s` (Tail) (`11x` faster)**.
4. **Symmetric 32-Slot (`8 GiB`) Head/Tail NVMe SSD + `2,048`-Tok `DFlash-2` KV Sync & `s1` / `auto` Thought Routing**: Co-persists 28L Head KV, 24L Tail KV (up to `640 MiB` `64K–128K` states with Flexible-RAM fallback), and `2,048`-token 5L `DFlash-2` KV + shortlist snapshots across 32 `Aged-LFU` NVMe SSD slots—achieving **`0.44 s` prefill (`46.7 tok/s`) on `13.2K`-token Turn 2 continuations**, **`0.58 s` (`52.2 tok/s`) on `5.5K` workspace switches**, and **`1.20 s` visible TTFT (`2.98x` faster)** with `"enable_thinking": false` or `"reasoning_effort": "auto"`.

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
| **1. Startup-to-Ready & Model Load** | **Head `12.96 s` / Tail `14.21 s`** | Warm boot-to-ready w/ verified-split stamps (`-90.9%`; model load Head `8.38 s` / Tail `7.98 s`) |
| **2. Live Free Memory Headroom** | **Head `2,264–3,660 MiB` / Tail `1,313–2,209 MiB`** | Free Direct RAM (idle to multi-WS cached; Free Flexible RAM: Head `420 MiB` / Tail `332–420 MiB`) |
| **3. Cold Prompt Prefill** | **`271.3 – 279.5 tok/s`** | `5K–13.1K` cold prompts; short-prompt raw TTFT `1.06–1.16 s`, visible TTFT **`1.04–1.23 s`** (`-66.5%`) |
| **4. Japanese Chat & Technical Decode** | **`35.22 – 40.74 tok/s`** | Streaming SSE (Qual `37.39`, arch `39.42–40.74 tok/s`; **`32.3–43.8 tok/s`** at `temperature = 0.6`) |
| **5. English Chat & Technical Decode** | **`35.52 – 40.29 tok/s`** | Streaming SSE **`39.23–39.40 tok/s`** (Qual `39.40`; `40.29 tok/s` & `1.04 s` TTFT at `reasoning_effort="none"`) |
| **6. C++20 / JSON / GBNF Tool Decode** | **`41.59 – 45.99 tok/s`** (JSON **`52.65`** / GBNF **`60.08 tok/s`**) | C++20 **`43.38–43.43 tok/s`** (`1.5K` 2-turn **`41.77 / 41.59 tok/s`**); `tool_choice="required"` **`60.08 tok/s`**; `json_schema` **`41.79 tok/s`** |
| **7. Non-Speculative Baseline (`M = 1`)** | **`25.75 – 26.55 tok/s`** | Pure 4.25-bit GPU decode (`28.79–32.59 tok/s` Suffix-only; `96/96` exact w/ `strict_determinism`) |
| **8. OpenCode Multi-Turn / WS Switch** | **`0.44 – 0.78 s` TTFT · `40.6 – 54.6 tok/s`** | `13.2K` Live-KV Turn 2 **`0.44 s` (`46.68 tok/s`)**; `5.5K` WS return **`0.58 s` (`52.23 tok/s`)**; 32-slot SSD sync |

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

Run all 9 offline host test suites (`46` tests, zero PS5 traffic):

```bash
python3 -B -m unittest discover -s tests -v
```

See the [Documentation Index](docs/README.md), [Getting Started Guide](docs/getting-started.md), [Architecture Reference](docs/architecture.md), [OpenAI & ATEM API Reference](docs/application.md), and [Project Status](docs/project-status.md). Committed console flags in [`config/development.json`](config/development.json) remain disabled (`false`), and automated CI / GitHub Actions remain disabled.

Project-authored code is [MIT licensed](LICENSE); `meta-models/Muse-Glimmer-1.5-30B` weights are Apache-2.0 (see [`docs/dependencies-and-licenses.md`](docs/dependencies-and-licenses.md)). Model weights, SDKs, and binaries are not bundled. Unofficial community research project, unaffiliated with Sony Interactive Entertainment or Meta.

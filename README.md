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
| **最大コンテキスト長** | **`1,048,576` トークン（`1M` / 100万トークン）** | **`65,536` トークン（`64K`）** |
| **先読み（投機デコード）** | 公式 **5層 `DFlash-2`**（`1.80 GiB`・Sequoia `CTree-4/6`）＋ **Head 28層オーバーラップ先読み（Dual-Root `2×2` 2分岐＋確率サンプリング＋Suffix対応・的中率 `63.2〜68.3%` / 連鎖 `89.5%`）** ＋ Suffix Fast-Fire（**`temp > 0` ＆ GBNF `60.1 tok/s` 完全ロスレス**） | 蒸留 **1層 `GlimmerEagle1L`**（`133 MiB`）＋ Suffix `Tree-5` |
| **埋め込み層 (`token_embd`)** | Direct RAM ミラー常駐（**Head 推論時 SSD読込 `0 B`**） | NVMe `O_DIRECT` ＋ Flexible RAM キャッシュ（`28.2 MiB`） |
| **接続方法** | 家庭内 **1GbE 有線LAN** に繋ぐだけ（特殊ケーブル不要） | PS5 1台のみ（LAN経由でPCからAPI接続） |
| **通常会話・技術解説** | **`30.8 〜 44.3 tok/s`**（4種会話平均 **`36.03〜38.42 tok/s`**、`temp = 0.6` 時も **`29.6 〜 43.8 tok/s`**） | **`25.1 〜 29.8 tok/s`** |
| **コーディング / 長文1M / GBNF** | **`38.6 〜 62.3 tok/s`**（**6種総合平均 `41.12〜42.42 tok/s`**・コード平均 **`51.3〜53.4 tok/s`**・**未キャッシュ Prefill `342.5〜379.3 tok/s`**・**Head `278.5K` GDDR6 Hot RAM KV常駐 [SSD読込 `0`]**・**`37.1K` 永続NVMe Vault復元 `1.61〜1.73秒` / `51.9〜62.3 tok/s` (`4/4` 完全一致)**） | **`25.0 〜 47.8 tok/s`** |

---

### 1. メイン構成：PS5 × 2台 Full 4.25-bit 分散推論（`1M` コンテキスト）

30Bモデルを実用精度の高い **`4.25-bit`（`IQ4_XS`）** に保つには、モデル重みだけで **`13.12 GiB`**、さらに公式の5層先読みモデル `DFlash-2` に **`1.80 GiB`** が必要となり、16GBのPS5 1台には物理的に収まりません。

そこで2台のPS5を家庭内の **1GbE 有線LANスイッチ／ルーター** に接続し、前半28層と後半24層を分割常駐させるとともに、**融合 `PNP (RMSNorm) → X_fp16` ＆ 融合 `FGU (SwiGLU) → X_fp16` 直書き（`54 MiB` 分離 GL2 リング）＋ シングルパス非対称4-Wave64 `128×128` 純粋FP16 GEMM ＋ 単一パス Wave64 `GQA-16` 直接 `Q8_0/Q4_0` 量子化読込 Prefill FlashAttention（`4 MiB` GL2 完全常駐）＋ PHOTON流 1パス有効局所KVスパン限定 ＋ Tail受信裏GPU完全並列 ＋ Head `4,096` ページ（`262K` tok = `728.0 MiB`、GPU窓と合算 `278.5K` tok 完全GDDR6常駐）Hot RAM KV Ring ＋ 1M ページ単位 永続NVMe KV Vault ＆ Quest Top-K 厳密ウィンドウAttention** を組み合わせることで、**量子化劣化やトークン切り捨てを一切行わずに `1,048,576` トークン（`1M` コンテキスト）・未キャッシュ Prefill `342.5〜379.3 tok/s`・一度読んだ長文資料の再起動後 `1.61秒`（`80.0倍`）即時復元・平均 `~41.1〜42.4 tok/s` の高速応答**を両立しています。

#### 2台の役割分担とメモリ配置

| ノード | 役割 | GDDR6 Direct RAM 常駐データ | 稼働時の空きメモリ余裕 |
| --- | --- | --- | --- |
| **PS5 #1（Head）** | OpenAI API窓口（`:8088`）<br>＋ **前半 28層**（Layer `0–27`） | ・前半28層 **`IQ4_XS`** 重み（`6.70 GiB`）<br>・`token_embd` 全行RAMミラー（`1.33 GiB` / SSD読込 `0 B`）<br>・前半28層 **`1M` 階層型KV ＋ `4,096` ページ GDDR6 Hot RAM KV Ring（`728.0 MiB` ＝ `278,528 tok` 完全GDDR6常駐・SSD読込 `0`）＋ 永続NVMe KV Vault**（GPU厳密窓 `16K` = `45.5 MiB` ＋ `32,768` ページ / `2M tok` NVMe Vault）＋ `54 MiB` `X_fp16` GL2リング | Direct: **`1,803 〜 3,206 MiB`**<br>Flexible: **`419 〜 420 MiB`** |
| **PS5 #2（Tail）** | 内部RPC（`:8089`）<br>＋ **後半 24層**（Layer `28–51`）<br>＋ **5層 `DFlash-2` 先読み** | ・後半24層＋`output.weight` **`IQ4_XS`** 重み（`6.41 GiB`）<br>・公式 **5層 `DFlash-2`** ドラフトモデル（`1.80 GiB`）<br>・頻出 `token_embd` RAMミラー（`0.89 GiB` / ヒット率 `97.4%`）<br>・後半24層 **`1M` 階層型KV ＋ `256` ページ Hot RAM Ring ＋ 永続NVMe KV Vault**（GPU厳密窓 `16K` = `39.0 MiB` ＋ `32,768` ページ / `2M tok` NVMe Vault）＋ `2,048 tok` `DFlash-2` KV ＋ `54 MiB` `X_fp16` GL2リング | Direct: **`1,239 〜 2,315 MiB`**<br>Flexible: **`332 〜 420 MiB`** |

#### 高速化を支える4つの仕組み

1. **RDNA 2 Wave64 専用シェーダ（高速 `_c1` デフォルト・`N_CP=2` `_c4` 2-WG/WGP・協調 `multi_c4`）＆ `1 KiB` LDS 2ニブル辞書展開**
   * 起動時に全重みをWave64メモリアクセスに最適化した `SOA4` タイルへインプレース転置し、Prefill GEMM・`DFlash-2` 短縮語彙ヘッドから単列高速 `_c1`（デフォルト有効、`"ps5_strict_determinism": true` 指定で `_c2` 統一検算へ切替可能）および多列検算（`_c2〜_c6`・`7〜16` 列協調 `multi_c4`）まで `IQ4_XS` の非線形4bit展開をLDS上の2ニブル辞書引き（`f16vec2`）と128-bit `uvec4` バースト読込で実行します。1台あたり実効 **`~365 GB/s`** の帯域を引き出し、先読みなしの純粋4.25-bit速度自体も **`26.50〜26.55 tok/s`** を達成しています。
2. **対称アイドル先読み（Head 28層 Dual-Root `2×2` / 確率サンプリング / Suffix 先読み ＋ Tail アイドル Pass-B）・`Q4AM` Top-3 `Aged-LFU` 短縮語彙・Sequoia `CTree-4/6` 5層 `DFlash-2` ＆ 2段階 `Q4SK` 完全ロスレス木棄却**
   * PS5 #1（Head）が前半28層を計算している `~25.5 ms` のTail GPU空き時間に継続 Pass-B（`~6.8 ms`）を裏実行して24Bヒント（単一線形 `3..4` 列に加え、2候補競合時の **Dual-Root `2×2` 2分岐 `[b1, a_d0]` ＋ `[b2, b2_d0]` `_c4` パケット**）を先行配信し、逆にTailが後半24層＋LMH＋`DFlash-2` を計算している `~20 ms` のHead GPU空き時間に **Head本体の実28層 `IQ4_XS` トランクを `seq 0 / seq 1 + seq 2` 上で先行実行（追加VRAM `0 B`・`temp = 0.0` 的中率 `63.2〜68.3%` / 連鎖 `89.5%`・`temp = 0.6` 確率サンプリング時も高確信2列先読みで的中率 `54.8〜57.1%`・セッション内 `>= 12`-gram Suffix一致先読み対応）** することで、的中ステップのHead 28層待ち時間を `0.00 ms` へ隠蔽します。`Q4AM` Top-3事前シード `4,096` 動的 `Aged-LFU` 短縮語彙（49K短縮語彙LMH `0.7 ms`）と `B=4, mv=3`（`_c4`）基底＋連続チェイン時の動的拡張により、**会話＋コーディング6種総合平均 `41.12〜42.42 tok/s`（4種会話平均 `36.03〜38.42 tok/s`・コーディング平均 `51.30〜53.38 tok/s`・JSON `61.22〜62.30 tok/s`）** を達成。さらに **`Q4SK` 短縮サンプリングパケット（`6,224 B`/列、通信量 `-99.23%`）** とインバンド `FCOL` 全語彙フォールバックにより、**`temperature = 0.6` 時も総合平均 `38.1〜40.3 tok/s`（JSON `59.17 tok/s`）**、厳格な GBNF 制約下でも **`tool_choice="required"` `60.08 tok/s`（`2.50倍`）・`response_format: json_schema` `41.79 tok/s`（`1.73倍`、完全一致）** を達成しています。
3. **融合 `PNP (RMSNorm) → X_fp16` ＆ 融合 `FGU (SwiGLU) → X_fp16` 直書き（`54 MiB` 分離 GL2 リング）・シングルパス非対称4-Wave64 `128×128` 純粋FP16 GEMM・単一パス Wave64 `GQA-16` 直接 `Q8_0/Q4_0` 読込 Prefill FlashAttention（`4 MiB` GL2 常駐）・PHOTON流 1パス有効局所KVスパン限定・Tail `1GbE` ダブルバッファ受信裏GPU並列 ＆ 高速起動（`-90.9%`）**
   * 全116種カスタムSPIR-Vシェーダを `FuncVars = 0`（純粋SSA VGPR・SQC命令キャッシュ `<= 31,780 B <= 32,768 B` 厳守）で構築し、`54 MiB` 分離 GL2 リング（`[0..40 MiB)` `19,968` 次元 / `[40..54 MiB)` `6,656` 次元）上で **4列協調 `ps5_glim_pnp_fp16.comp`（Post-RMSNorm＋残差加算＋Pre-RMSNorm → `X_fp16` `128×32` タイル直書き）** と **`GLIM_FP16_FGU`（`SwiGLU → X_fp16` 直書き、`40.9 MiB` 中間FP32往復＋`glim_pack_x_fp16` 3ディスパッチ/層を完全排除）** を融合したうえで、`N = 65..1024`（実機GL2最適デフォルト `512`）の全大型行列（融合 `QKVG [8704, N]`・融合 `FGU + SwiGLU [19968, N]`・シグモイドゲート融合 `WOG [6656, N]`・`ffn_down [6656, N]`）を **シングルパス非対称4-Wave64（256スレッド）`128×128` 純粋 `v_pk_fma_f16` GEMM**（`SOA4` スケール8ステップ再利用で重みVMEM読込 `-58.3%`・`OpBitcast` 無変換ロード・`128-bit vec4` ストア・`3.0 Wave64/SIMD`）で駆動します。さらに **単一パス Wave64 `GQA-16` 直接 `Q8_0/Q4_0` 読込 Prefill FlashAttention（`ps5_glim_gqa16_prefill_fa.comp`、`4.52 KiB` LDS / `3 WGs/WGP`）** が `ggml-vulkan` 標準の `dequant_transpose` 展開パス・`mask_opt` パス・層あたり12回の全体バリアを100%排除し、同一KVヘッドに属する全16 GQAヘッド×4クエリ（`64` 行）を1ディスパッチで一括共有することで、**KVメモリ読込量を `-94.9%` 削減しつつ `16,384` セル Global KV 1ヘッド全体（`3.25 MiB`）および SWA KV 1ヘッド（`520 KiB`）を PS5 の `4.00 MiB` GL2 キャッシュへ完全常駐化** します。**`Vulkan_Host → Vulkan0` 横断 PHOTON流 1パス有効局所KVスパン限定スライス**・**Tail `:8089` ダブルバッファ `1GbE` 受信プリフェッチャ**・**非同期 `1M` Vault 退避** とあわせ、**未キャッシュ Prefill を `349.73〜371.09 tok/s`（`2.5K〜9.5K`、持続スロープ `379.34 tok/s`）・`37.1K` 長文＋2パスQuest検索込みでも `342.50 tok/s`（`108.31秒`、`248.1 tok/s` 比 `1.380倍`）** へ引き上げ、短文平均 TTFT も **`889〜943 ms`** に短縮しています。また GGUF Split の `SHA-256` 検証スタンプにより、**PS5起動から `/health` Ready までの時間を `142秒 → Head 12.97秒 / Tail 14.06秒`（約11倍高速化）** に短縮しています。
4. **`1M`（100万トークン）階層型 全件KV保持（Head `4,096` ページ `728.0 MiB` GDDR6 Hot RAM KV Ring ＝ `278.5K` 完全GDDR6常駐）＆ コンテンツアドレス型 永続NVMe KV Vault（再起動後も `1.61秒` / `80.0倍` 即時復元）＋ 128サブクエリ Z-Score Quest Top-K 厳密ウィンドウAttention**
   * `Muse-Glimmer-1.5-30B` の 3:1 ハイブリッド構造（39層 SWA-`2048` ＋ 13層 NoPE Global Attention）を活かし、物理GPU `kv_base` を `16,384` セル（`240` 常駐ページ `[4 Sink + 64 Recent + 172 Quest Top-K]` ＋ `16` Frontier書込ページ ＝ Head `45.5 MiB` / Tail `39.0 MiB`）に固定したまま、Head の余剰 Direct RAM 安全枠を活用して **Head Tier-1 GDDR6 Hot RAM KV Ring を `256 → 4,096` ページ（`262,144` トークン ＝ `728.0 MiB` Direct Memory 直マップ、GPU窓と合算 `278,528` トークンまで 100% GDDR6常駐・定常 Direct RAM 空き `>= 1.80 GiB` 確保）** へ拡張し、全 `1,048,576` トークン（`16,384` ページ）の `K=Q8_0, V=Q4_0` KVを **切り捨てゼロ・再量子化ゼロ** で GDDR6 Hot RAM Ring と **コンテンツアドレス型 `1M` 永続NVMe KV Vault（`32,768` ページ / `2M tok` `Aged-LFU`、累積 `PageHash128` 64トークン連鎖ハッシュ、`--normalize-perms` 耐性 `0777` 自動再取得、SWA-`2048` ＋ `DFlash-2` 補助チェックポイント付）** に完全保持します。`<= 15.3K tok` の通常会話・コーディングではページング負荷 **`0.00 ms`（6種総合平均 `41.12〜42.42 tok/s`）**、`> 16K〜278.5K tok` では **Head 側の Quest ページスワップインが `100.0%` GDDR6 RAM ヒット（`37.1K` 実測 `116/116` RAMヒット・Head NVMe SSD読込 `0` 回）** で完結し、**初回 `37.1K tok` 4-Needle パスキー検索で `4/4` 完全一致（Prefill `342.50 tok/s` [`108.31秒`]・Decode `52.89 tok/s`・Turn 2 Live-KV継続 `2.25秒` / `57.14 tok/s`）** を達成。さらに一度読んだ `37.1K` 長文資料は、**別セッションの新規質問で `1.73秒` Prefill（TTFT `1.98秒` ＝ 初回比 `75.4倍` 高速化、`4/4` 完全一致・Decode `58.42〜62.25 tok/s`）**、**PS5 2台すべてのアプリ完全終了＋権限正規化＋コールド再起動（RAM/VRAM `100%` 消去）後の新規質問でも `1.61秒` Prefill（TTFT `1.88秒` ＝ 初回比 `79.7〜80.0倍` 高速化、`4/4` 完全一致・Decode `51.87〜52.73 tok/s`）** でオンデマンド即時復元され、**`1M` 境界（`pos = 1,044,480 .. 1,044,934`）でも `38.60〜40.10 tok/s`（TTFT `0.93秒`）** の安定生成を実証済みです。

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

#### 【2台構成】PS5 × 2台 Full 4.25-bit（`IQ4_XS` · `1M` コンテキスト · 5層 `DFlash-2`）

| 計測項目 | 実測パフォーマンス | 計測条件・内訳 |
| --- | :---: | --- |
| **1. モデル起動・Ready到達時間** | **Head `12.97 秒` / Tail `14.06 秒`** | 検証スタンプ適用後の総起動時間（`-90.9%`、VRAMロード単体 Head `8.35 秒` / Tail `8.01 秒`） |
| **2. 稼働時 空きメモリ余裕** | **Head `1,803〜3,206 MiB` / Tail `1,239〜2,315 MiB`** | Direct RAM 空き（Head `728.0 MiB` `4,096`ページ Hot RAM KVリング常駐込みで定常 `>= 1.80 GiB` 確保、Flexible 空き: `419〜420 MiB`） |
| **3. 未キャッシュ Prompt Prefill** | **`342.5 〜 379.3 tok/s`** | `2.5K〜9.5K` **`349.7〜371.1 tok/s`（持続スロープ `379.34 tok/s`）** ／ **`37.1K` 長文＋2パスQuest＋Vault索引時 `342.50 tok/s`（`108.3秒`）**（短文平均TTFT **`0.89〜0.94 秒`**） |
| **4. 日本語 通常会話・技術解説** | **`30.80 〜 44.32 tok/s`** | SSE ストリーミング（`1M`＋永続Vault有効時 `30.80〜44.32 tok/s`、`temp = 0.6` 時 **`29.6〜43.8 tok/s`**） |
| **5. 英語 通常会話・技術解説** | **`34.71 〜 40.29 tok/s`** | SSE 技術解説 **`34.71〜39.42 tok/s`**（**6種総合平均 `41.12〜42.42 tok/s`・4種会話平均 `36.03〜38.42 tok/s`**） |
| **6. C++20 / JSON / GBNF ツール生成** | **`41.38 〜 45.99 tok/s`**（JSON **`58.78〜62.30 tok/s`** / GBNF **`60.08 tok/s`**） | C++20 **`41.38〜44.46 tok/s`**（2種コード平均 **`51.3〜53.4 tok/s`**）／ `tool_choice="required"` **`60.08 tok/s`**・`json_schema` **`41.79 tok/s`** |
| **7. 非投機ベースライン（先読みOFF）** | **`25.75 〜 26.55 tok/s`** | 純粋 4.25-bit GPU速度（Suffixのみ `28.79〜32.59 tok/s`、`strict_determinism` 時 `96/96` 完全一致） |
| **8. `37K〜1M` 永続NVMe Vault復元 / 検索** | **Head RAMヒット `100%` ・ 再起動後 `1.61 秒`（`80.0倍`）** | **`37.1K` 4-Needle `4/4` 完全一致（Head `116/116` GDDR6 RAMヒット [SSD読込 `0`]・別セッション `1.73秒` / `58.42 tok/s`・再起動後 `1.61秒` / `51.87〜52.73 tok/s`）**／ **`1M` 境界 `38.60〜40.10 tok/s`** |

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
          "name": "Muse Glimmer 1.5 30B (Dual-PS5 1M)",
          "family": "muse-glimmer",
          "reasoning": true,
          "temperature": true,
          "tool_call": true,
          "interleaved": { "field": "reasoning_content" },
          "limit": { "context": 1048576, "output": 32768 }
        }
      }
    }
  }
}
```
> 1台構成（`64K`）で使う場合は `"limit": { "context": 65536, "output": 16384 }` に設定してください。詳しいビルド・量子化・ステージング手順は [`docs/getting-started.md`](docs/getting-started.md) を参照してください。

---

### 5. オフライン検証・ディレクトリ構成・ライセンス

ホストPC上でPS5実機通信を一切行わずに全10スイート（51テスト：契約・量子化設計・116種SPIR-Vシェーダ検証・ATEM/`json_schema` GBNF・Dual-PS5 `Q4AM`/`Q4SK`/`FCOL` 圧縮RPC・融合 `PNP/FGU → X_fp16` ＆ シングルパス `128×128` FP16 GEMM 0-ULP一致・単一パス Wave64 `GQA-16` 直接量子化 Prefill FA 数値一致・PHOTON 有効局所KVスパン限定 0-ULP一致・Head `4,096` ページ GDDR6 Hot RAM KVリング ＆ `1M` 階層型 NVMe+RAM KV 非同期Vault永続化）を一括検証できます：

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
1. **Dual-PS5 Full 4.25-Bit (`IQ4_XS`, Main / Recommended)** — Splits all 52 layers across two PS5 consoles over standard home `1GbE` wired LAN with zero low-bit quantization loss, a **`1M` (`1,048,576`-token) lossless hierarchical NVMe+RAM KV + Content-Addressable Persistent NVMe KV Vault (`1.7–1.8 s` instant cross-session & post-reboot long-document restore) + Quest Top-K context window**, and the official 5-layer `DFlash-2` block-diffusion drafter.
2. **Single-PS5 2-Bit Hybrid (`Profile B`, Standalone)** — Fits all 52 layers permanently inside a single PS5's 16 GB GDDR6 memory (`0 B/token` runtime SSD weight streaming) with a `64K` context window and a distilled 1-layer `GlimmerEagle1L` draft head.

| Feature | **Dual-PS5 Configuration (Main / Recommended)** | **Single-PS5 Configuration (Standalone)** |
| --- | --- | --- |
| **Design Goal** | Lossless **Full 4.25-bit** quality & maximum speed across 2 PS5s | Fit all 52 dense layers inside **one 16 GB PS5** under `10 GiB` disk |
| **Total Unified Memory** | **32 GB GDDR6** (`16 GB × 2`) | **16 GB GDDR6** (`16 GB × 1`) |
| **Weight Quantization** | **`IQ4_XS` (`4.25 bpw`)** across all 52 layers + LM Head | `IQ4_XS` / `IQ3_XXS` attention & edges + **`IQ2_XS` / `IQ2_S` (`~2.5 bpw` avg)** mid-FFNs |
| **Context Window** | **`1,048,576` tokens (`1M`)** | **`65,536` tokens (`64K`)** |
| **Speculative Drafter** | Official **5-Layer `DFlash-2`** (`1.80 GiB`, Sequoia `CTree-4/6`) + **Head 28L Pipeline Prefetch (Dual-Root `2×2`, Stochastic & Live-Suffix; `63.2–68.3%` hit / `89.5%` chain)** + Suffix Fast-Fire (**Lossless `temp > 0` & `60.1 tok/s` GBNF**) | Distilled **1-Layer `GlimmerEagle1L`** (`133 MiB`) + Suffix `Tree-5` |
| **Embeddings (`token_embd`)** | Direct-RAM mirror (**`0 B` Head runtime SSD reads**) | NVMe `O_DIRECT` + `28.2 MiB` Flexible-RAM row cache |
| **Physical Wiring** | Standard home **1GbE wired LAN switch/router** | Single PS5 on LAN |
| **Chat / Technical Prose** | **`30.8 – 44.3 tok/s`** (**`36.03–38.42 tok/s`** 4-chat mean; `29.6 – 43.8 tok/s` at `temp = 0.6`) | **`25.1 – 29.8 tok/s`** |
| **Coding / `1M` Long-Ctx / GBNF** | **`38.6 – 62.3 tok/s`** (**`41.12–42.42 tok/s` 6-workload mean**; **`51.3–53.4 tok/s`** code mean; **`342.5–379.3 tok/s` Cold Prefill**; **Head `278.5K` 100% GDDR6 Hot RAM KV [`0` SSD reads]**; **`37.1K` Persistent NVMe Vault restore `1.61–1.73 s` (`80.0x`)**) | **`25.0 – 47.8 tok/s`** |

---

### 1. Main Architecture: Dual-PS5 Full 4.25-Bit (`IQ4_XS`, `1M` Context)

Keeping all 52 layers of a 30B dense model at **`4.25-bit` (`IQ4_XS`)** requires **`13.12 GiB`** for weights plus **`1.80 GiB`** for the official 5-layer `DFlash-2` draft assistant—exceeding a single 16 GB console. Connecting two PS5 consoles via an ordinary `1GbE` Ethernet switch eliminates 2-bit quantization degradation while pairing **`35–50+ tok/s`** sustained generation speed with a **`1,048,576`-token (`1M`) lossless hierarchical KV context window**.

#### Node Placement & GDDR6 Memory Budget

| Console | Role | GDDR6 Direct-RAM Residency | Live Free Memory Headroom |
| --- | --- | --- | --- |
| **PS5 #1 (Head)** | OpenAI HTTP/SSE (`:8088`)<br>+ **First 28 Layers** (`0–27`) | • Layers `0–27` **`IQ4_XS`** weights (`6.70 GiB`)<br>• Full `token_embd` RAM mirror (`1.33 GiB`, `100%` hit, `0 B` SSD I/O)<br>• 28-layer **`1M` Tiered KV + `4,096`-page GDDR6 Hot RAM KV Ring (`728.0 MiB` = `278,528`-tok 100% GDDR6 window, `0` SSD reads) + Persistent NVMe KV Vault** (`16K` GPU window `45.5 MiB` + `32,768`-page/`2M`-tok NVMe Vault) + `54 MiB` `X_fp16` GL2 ring | Direct: **`1,803 – 3,206 MiB`**<br>Flexible: **`419 – 420 MiB`** |
| **PS5 #2 (Tail)** | Binary RPC (`:8089`)<br>+ **Last 24 Layers** (`28–51`)<br>+ **5-Layer `DFlash-2`** | • Layers `28–51` + `output.weight` **`IQ4_XS`** (`6.41 GiB`)<br>• Official **5-Layer `DFlash-2`** assistant (`1.80 GiB`)<br>• Frequent-row `token_embd` RAM mirror (`0.89 GiB`, `97.4%` hit)<br>• 24-layer **`1M` Tiered KV + `256`-page Hot RAM Ring + Persistent NVMe KV Vault** (`16K` GPU window `39.0 MiB` + `32,768`-page/`2M`-tok NVMe Vault) + `2,048`-tok `DFlash-2` KV + `54 MiB` `X_fp16` GL2 ring | Direct: **`1,239 – 2,315 MiB`**<br>Flexible: **`332 – 420 MiB`** |

#### Four Key Performance Pillars

1. **Wave64 `SOA4` Kernels (Fast `_c1` Default, `N_CP=2` `_c4` 2-WG/WGP & Cooperative `multi_c4`) + `1 KiB` LDS 2-Nibble `f16vec2` Lookup**: At startup, all quantized matrices are transposed in-place into Wave64-coalesced `SOA4` tiles (`0 B` extra VRAM). Batch Prefill GEMM, `DFlash-2` shortlist LM Head, fast single-column `_c1` (`ps5_strict_determinism = false` default, with per-request `"ps5_strict_determinism": true` opt-in), and multi-column verification (`_c2.._c6` + `7..16`-col cooperative `multi_c4`) use a `1 KiB` on-chip LDS 2-nibble `f16vec2` lookup table and `uvec4` 128-bit burst weight loads—reaching **`26.50–26.55 tok/s` non-speculative (`M = 1`) 4.25-bit decode**.
2. **Symmetric Head 28L Speculative Pipeline Prefetch (Dual-Root `2×2`, Stochastic & Live-Suffix; `63.2–68.3%` Hit / `89.5%` Chain), `Q4AM`-Preseeded `Aged-LFU` Shortlist, Sequoia `CTree-4/6` 5-Layer `DFlash-2` & Lossless `temp > 0` / GBNF Tree Rejection**: Eliminates reciprocal GPU pipeline bubbles at `0 B` extra VRAM—running a `~6.8 ms` Pass-B continuation inside Tail's `25.5 ms` idle window (`DualPrefetchHintPayload`, including **Dual-Root `2×2` multi-branch `_c4` `[b1, a_d0]` + `[b2, b2_d0]` packets** on close root margins) while running Head's real 28-layer `IQ4_XS` trunk across `seq 0` or `seq 1 + seq 2` during Tail's `20 ms` execution window (`63.2–68.3%` hit rate, `89.5%` chained hit rate at `temp = 0.0`; high-confidence 2-column prefetch at `temperature >= 0.25` yielding `54.8–57.1%` hit rate at `temp = 0.6`; plus live-session `>= 12`-gram verbatim Suffix continuation prefetch). Paired with `Q4AM` top-3 `Aged-LFU` shortlist pre-seeding (`0.7 ms` 49K shortlist LMH), fused single-submit `DFlash-2` (`B=4` `_c4` base + dynamic `B=8` on-hit chain), and **`6,224-byte` `Q4SK` packets (`-99.23%` LAN traffic)** + in-band `FCOL` fallback, it achieves **`41.12–42.42 tok/s` 6-workload mean** (`36.03–38.42 tok/s` 4-chat mean, **`51.30–53.38 tok/s` coding mean**, `61.22–62.30 tok/s` JSON), **`38.1–40.3 tok/s` mean at `temperature = 0.6`** (`59.17 tok/s` JSON), **`60.08 tok/s` (`2.50x`) under strict `tool_choice="required"` GBNF**, and **`41.79 tok/s` (`1.73x`, bit-exact) under OpenAI `response_format: json_schema`**.
3. **Fused `PNP (RMSNorm) -> X_fp16` & `FGU (SwiGLU) -> X_fp16` Direct Tile Packing (`54 MiB` Disjoint GL2 Ring), Single-Pass Asymmetric-Wave 4-Wave64 `128×128` Pure-FP16 GEMM, Single-Pass Wave64 `GQA-16` Direct-Quantized `Q8_0/Q4_0` Prefill FlashAttention (`4 MiB` GL2 Resident), Cross-Backend PHOTON Active-KV Slicing, Double-Buffered Tail `1GbE` RX Prefetcher & Fast Boot (`-90.9%`)**: Compiles all 116 custom SPIR-V shaders with `FuncVars = 0` (100% pure SSA VGPR accumulators, `<= 31,780 B <= 32,768 B` SQC I-cache), fuses 4-column Post-RMSNorm + Residual Add + Pre-RMSNorm directly into `X_fp16` `128×32` tiles (`ps5_glim_pnp_fp16.comp`, `[40..54 MiB)`) and fuses `FGU` `SwiGLU` directly into `X_fp16` tiles (`GLIM_FP16_FGU`, `[0..40 MiB)`, eliminating `40.9 MiB` intermediate FP32 round-trips + `3` `glim_pack_x_fp16` dispatches & barriers per layer), and routes all `N = 65..1024` (`512` GL2-optimal Dual-PS5 default) `IQ4_XS` matrices (`QKVG [8704, N]`, `FGU + SwiGLU [19968, N]`, sigmoid-gated `WOG [6656, N]`, and `ffn_down [6656, N]`) through a single-pass asymmetric-wave 256-thread `BM=128 × BN=128` `v_pk_fma_f16` GEMM (`8`-step `SOA4` scale reuse `-58.3%` weight VMEM loads, zero-instruction `OpBitcast` `X_fp16` unpack, `128-bit` `vec4` outputs, `3.0` Wave64s/SIMD). Paired with a **dedicated 4-Wave64 `GQA-16` Direct-Quantized `Q8_0/Q4_0` Prefill FlashAttention kernel (`ps5_glim_gqa16_prefill_fa.comp`, `4.52 KiB` LDS, `3` WGs/WGP)** that eliminates 100% of `ggml-vulkan` `dequant_transpose` passes, `mask_opt` passes, and 12 per-layer full-GPU barriers—sharing all 16 GQA Q-heads × 4 query tokens (`64` Q-rows) in a single dispatch to **cut KV memory traffic by `-94.9%` while keeping an entire `16,384`-token Global KV head (`3.25 MiB`) and SWA KV head (`520 KiB`) resident inside PS5's `4.00 MiB` GL2 cache**—plus **cross-backend `Vulkan_Host -> Vulkan0` PHOTON single-pass 64-cell-aligned `[active_c0..active_c1)` bounded KV-span slicing** and **Tail's double-buffered `1GbE` `TailPrefillRxPrefetcher`**, cold uncached prefill reaches **`349.73–371.09 tok/s`** (`2.5K–9.5K`, **`379.34 tok/s` sustained slope**) and **`342.50 tok/s` (`108.31 s`, `1.380x` vs. `248.1 tok/s`)** across `37.1K` cold tokens + 2-pass Quest (`0.89–0.94 s` short-prompt mean TTFT), while GGUF split SHA-256 stamp caching cuts console boot-to-ready time from **`142 s -> 12.97 s` (Head) / `14.06 s` (Tail) (`11x` faster)**.
4. **`1M` (`1,048,576`-Token) Hierarchical Full-Retention KV (Head `4,096`-Page `728.0 MiB` GDDR6 Hot RAM KV Ring = `278.5K` 100% GDDR6 Window) + Content-Addressable Persistent NVMe KV Vault (`1.61 s` / `80.0x` Instant Post-Reboot Restore) & 128-Subquery Z-Score Quest Top-K Exact-Window Attention**: Exploits `Muse-Glimmer-1.5-30B`'s 3:1 hybrid architecture (39 SWA-`2048` layers + 13 NoPE Global layers) by capping physical GPU `kv_base` at `16,384` cells (`240` Resident Pool frames `[4 Sink + 64 Recent + 172 Quest Top-K]` + `16` Frontier frames = `45.5 MiB` Head / `39.0 MiB` Tail) while expanding Head's Tier-1 GDDR6 Hot RAM KV Ring from `256 -> 4,096` pages (**`262,144` ring tokens = `728.0 MiB` Write-Back Direct Memory + `16,384` GPU cells = `278,528` tokens 100% GDDR6-resident with `>= 1.80 GiB` steady-state free Direct RAM preserved**) and retaining 100% of `K=Q8_0, V=Q4_0` KV across up to `1,048,576` tokens losslessly in a **`32,768`-page (`2M`-token) `Aged-LFU` Content-Addressable Persistent NVMe KV Vault** (`PageHash128` cumulative 64-token hash chain, `--normalize-perms`-immune `0777` adoption, plus SWA-`2048` & `DFlash-2` aux checkpoints; `0%` token dropping, `0%` KV precision loss). Sessions `<= 15.3K` tokens incur **`0.00 ms` paging overhead (`41.12–42.42 tok/s` 6-workload mean)**; sessions `> 16K..278.5K` achieve **`100.0%` GDDR6 RAM tier hits on Head (`116/116` RAM hits, `0` Head NVMe SSD reads)** via 128-subquery Z-scored `FP16 (min_K, max_K)` Quest retrieval + Causal Neighbor Halo + `:8089` Head->Tail page sync (`<= 304 B`)—verified at **`4/4` exact passkey recall on a `37.1K`-token haystack (`342.50 tok/s` [`108.31 s`] cold prefill, `52.89 tok/s` Turn-1 decode, `2.25 s` / `57.14 tok/s` Turn-2 Live-KV synthesis)**, **instant on-demand restoration of `36,992` tokens (`578` pages) on a brand-new cross-session question in `1.73 s` prefill / `1.98 s` TTFT (`75.4x` faster, `4/4` exact recall @ `58.42–62.25 tok/s`)**, **instant restoration after a full cold reboot + permission normalization on BOTH PS5 consoles (`100%` RAM/VRAM wipe) in `1.61 s` prefill / `1.88 s` TTFT (`79.7–80.0x` faster, `4/4` exact recall @ `51.87–52.73 tok/s`)**, and **`38.60–40.10 tok/s` at the `1M` boundary (`pos = 1,044,480 .. 1,044,934`, `0.93 s` TTFT)**.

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

#### [Dual-PS5] Full 4.25-Bit (`IQ4_XS` · `1M` Context · 5-Layer `DFlash-2`)

| Benchmark Category | Measured Performance | Conditions & Breakdown |
| --- | :---: | --- |
| **1. Startup-to-Ready & Model Load** | **Head `12.97 s` / Tail `14.06 s`** | Warm boot-to-ready w/ verified-split stamps (`-90.9%`; model load Head `8.35 s` / Tail `8.01 s`) |
| **2. Live Free Memory Headroom** | **Head `1,803–3,206 MiB` / Tail `1,239–2,315 MiB`** | Free Direct RAM (`>= 1.80 GiB` Head steady-state WITH `728.0 MiB` `4,096`-page Hot RAM KV Ring mapped; Flexible: `419–420 MiB`) |
| **3. Cold Prompt Prefill** | **`342.5 – 379.3 tok/s`** | `2.5K–9.5K` **`349.7–371.1 tok/s` (`379.34 tok/s` slope)**; **`37.1K` cold + 2-pass Quest + Vault-indexed `342.50 tok/s` (`108.3 s`)**; mean TTFT **`0.89–0.94 s`** |
| **4. Japanese Chat & Technical Decode** | **`30.80 – 44.32 tok/s`** | Streaming SSE (`30.80–44.32 tok/s` w/ `1M` + Vault active; **`29.6–43.8 tok/s`** at `temperature = 0.6`) |
| **5. English Chat & Technical Decode** | **`34.71 – 40.29 tok/s`** | Streaming SSE **`34.71–39.42 tok/s`** (**`41.12–42.42 tok/s` 6-workload mean**, **`36.03–38.42 tok/s` 4-chat mean**) |
| **6. C++20 / JSON / GBNF Tool Decode** | **`41.38 – 45.99 tok/s`** (JSON **`58.78–62.30`** / GBNF **`60.08 tok/s`**) | C++20 **`41.38–44.46 tok/s`** (**`51.3–53.4 tok/s`** 2-code mean); `tool_choice="required"` **`60.08 tok/s`**; `json_schema` **`41.79 tok/s`** |
| **7. Non-Speculative Baseline (`M = 1`)** | **`25.75 – 26.55 tok/s`** | Pure 4.25-bit GPU decode (`28.79–32.59 tok/s` Suffix-only; `96/96` exact w/ `strict_determinism`) |
| **8. `37K–1M` Persistent NVMe Vault / Recall** | **`100%` Head RAM Hit · `1.61 s` Post-Reboot (`80.0x`)** | **`37.1K` 4-Needle `4/4` recall (Head `116/116` GDDR6 RAM hits [`0` SSD reads]; Cross-Session `1.73 s` / `58.42 tok/s`; Post-Reboot `1.61 s` / `51.87–52.73 tok/s`)**; **`1M` boundary `38.60–40.10 tok/s`** |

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

Run all 10 offline host test suites (`51` tests, zero PS5 traffic):

```bash
python3 -B -m unittest discover -s tests -v
```

See the [Documentation Index](docs/README.md), [Getting Started Guide](docs/getting-started.md), [Architecture Reference](docs/architecture.md), [OpenAI & ATEM API Reference](docs/application.md), and [Project Status](docs/project-status.md). Committed console flags in [`config/development.json`](config/development.json) remain disabled (`false`), and automated CI / GitHub Actions remain disabled.

Project-authored code is [MIT licensed](LICENSE); `meta-models/Muse-Glimmer-1.5-30B` weights are Apache-2.0 (see [`docs/dependencies-and-licenses.md`](docs/dependencies-and-licenses.md)). Model weights, SDKs, and binaries are not bundled. Unofficial community research project, unaffiliated with Sony Interactive Entertainment or Meta.

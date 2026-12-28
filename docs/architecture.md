# Architecture

`PS5-MuseGlimmer-1.5` runs the 52-layer, 30B-parameter dense Transformer **Muse-Glimmer-1.5-30B** (`hidden_size = 6656`, `intermediate_size = 19968`, `vocab_size = 202048`, `32` Q / `2` KV GQA `head_dim = 128`, sigmoid attention output gate `wqkv_gate`, `inkling2` BPE) natively on PlayStation 5 (`Title PPSA99195`, port `8088`) across two supported operating modes:

1. **Main Mode — Dual-PS5 Full 4.25-Bit (`IQ4_XS`, `28L + 24L`, `128K` Context)**: Splits all 52 layers in lossless `4.25-bit` (`IQ4_XS`) across two PS5 consoles connected via `1GbE` wired Ethernet, paired with the single-submit 5-layer `DFlash-2` block-diffusion drafter (4,096-slot `Aged-LFU` shortlist + Sequoia `CTree-4/6`), zero-wait `Suffix Fast-Fire`, lossless `Q4SK` + `FCOL` stochastic and GBNF tree rejection (`temperature > 0`, `tool_choice="required"`, `response_format: json_schema`), `128`-Q tiled Prefill FlashAttention, verified-split fast-boot SHA-256 stamps (`12.96 s / 14.21 s`), and symmetric 32-slot (`8 GiB`) Head/Tail NVMe SSD + `2,048`-token `DFlash-2` KV cache synchronization.
2. **Standalone Mode — Single-PS5 2-Bit Hybrid (`profile_b_resident`, `64K` Context)**: Packs all 52 layers into 5 GDDR6 Direct-RAM suballocation banks (`7.95 GiB`) on a single PS5 using asymmetric `IQ4_XS` / `IQ3_XXS` / `IQ2_S` / `IQ2_XS` quantization and a distilled 1-layer `GlimmerEagle1L` draft head.

![Dual-PS5 Full 4.25-bit Cluster Architecture](dual_ps5_setup.png)

---

## 1. Dual-PS5 Full 4.25-Bit Pipeline (`28L Head + 24L Tail`, `128K` Context)

### Memory Split & Direct-RAM Embedding Mirror
* **PS5 #1 (`Head`, Layers `0–27`, `:8088` HTTP/SSE)**:
  * `6.704 GiB` of pure `IQ4_XS` (`4.25 bpw`) weights transposed in-place into `SOA4` Wave64 tiles.
  * `1.331 GiB` (`1,364 MiB`) full Write-Back Direct-RAM mirror of `token_embd.weight` (`Q8_0`, all `202,048` rows) via `ImmutableRowCache::DirectFileMirror` (gated by a `>= 1,344 MiB` free Direct-RAM floor), achieving `100.00%` RAM hits (`0 B` runtime NVMe reads) while leaving **`2,184.8 MiB` Direct RAM** and **`421.0 MiB` Flexible RAM** free.
* **PS5 #2 (`Tail`, Layers `28–51` + `output.weight` + 5-Layer `DFlash-2`, `:8089` RPC)**:
  * `6.412 GiB` of pure `IQ4_XS` trunk + LM Head weights (`SOA4` tiled).
  * `1.804 GiB` 100% Direct-RAM official **5-Layer `DFlash-2` block-diffusion assistant** (`meta-models/Muse-Glimmer-1.5-30B-assistant`, `"MGDFL251"`).
  * `~886 MiB` (`~131K`-row) Direct-RAM prefix mirror of `token_embd.weight` + `SetBank` cache (`97.37%` hit rate) + 2 hot Direct-RAM slots backed by a symmetric 32-slot (`8 GiB`, `Aged-LFU`) NVMe SSD prefix & `2,048`-token 5-layer `DFlash-2` `Q8_0/Q4_0` KV store (with `640 MiB` Flexible-RAM fallback for `64K–128K` snapshots), retaining **`1,211–2,209 MiB` Direct RAM** and **`332–392 MiB` Flexible RAM** free at `131,072` (`128K`) context.
  * **Tamper-Evident Verified-Split Fast Boot**: Persists SHA-256 verification stamps (`path + bytes + expected_sha256 + st_ino + st_mtime + 3 × 64 KiB head/mid/tail spot_sha256`) under `/app0/glimmer15-runtime/verified-splits`, cutting console `startup_to_ready_ms` from `142.2 s / 139.1 s` down to **`12.96 s` (Head) / `14.21 s` (Tail) (`-90.9%`)**.

### RDNA 2 Wave64 Compute & Speculative Execution
* **`1 KiB` LDS 2-Nibble `IQ4NL` `f16vec2` LUT + Cooperative Activation Sharing (`_c1.._c6`, `multi_c4` & Batch GEMM)**: [`ps5_glim_gemm_soa.comp`](../native/app/ps5_glim_gemm_soa.comp), [`ps5_glim_dflash2_lmh_sl.comp`](../native/app/ps5_glim_dflash2_lmh_sl.comp), [`ps5_glim_mmv.comp`](../native/app/ps5_glim_mmv.comp), [`ps5_glim_qkvg.comp`](../native/app/ps5_glim_qkvg.comp), and [`ps5_glim_ffn_gu.comp`](../native/app/ps5_glim_ffn_gu.comp) initialize a `256 × uint32_t` (`1 KiB`) LDS lookup table mapping every byte of `IQ4_XS` nibbles directly to an IEEE-754 `f16vec2` pair with `uvec4` 128-bit burst loads and `[2][N_CP][4][64]` double-buffered cooperative activation tiles (`~365 GB/s` effective bandwidth per PS5, `26.55 tok/s` non-speculative `M = 1`, and `96/96` bit-exact equivalence when `"ps5_strict_determinism": true` unifies `M = 1` onto `_c2` `GLIM_PK_FP16`).
* **Single-Submit Fused `DFlash-2` (`6.23 ms`), Aged-LFU Shortlist, Sequoia `CTree-4/6` & Lossless Stochastic/GBNF `Q4SK`/`FCOL` Tree Rejection**: Tail manages `4,096` dynamic row4-group shortlist slots via a 64-way `Aged-LFU` tournament, fuses KV ring injection (`0.20 ms` zero-copy), all 5 `DFlash-2` layers, step-0 49K shortlist LMH, and `mode == 6` (`PAIRWISE_16X16` BF16 codebook transition scorer in [`ps5_glim_dflash2_ops.comp`](../native/app/ps5_glim_dflash2_ops.comp)) into one Vulkan submit, and constructs hardware-cost-aware Sequoia trees (`root_wide_rescue` + dynamic `CTree-6` promotion) paired with `Suffix Fast-Fire` and speculative `DFlash-2` overlap behind `Q4SK -> SACK` RTT. Over **`6,224-byte` `Q4SK` packets (`-99.23%` vs `808 KiB` full logits)** with in-band `kDualStochFetchColMagic` (`"FCOL"`) full-column fallback when Top-512 candidates are all GBNF-masked, it achieves **`40.3 tok/s` stochastic mean (`temp = 0.6`)**, **`60.08 tok/s` (`2.50x`) under strict `tool_choice="required"` GBNF**, and **`41.79 tok/s` (`1.73x`, `exact_match = true`) under `response_format: json_schema`**.
* **`128`-Q Tiled Prefill FA, Full-Path GPU-Direct Wire Packing & Two-Ended Pipeline Chunking**: Combines `kPrefillFaChunkQ = 128` FlashAttention Q-tiling (`271.3–279.5 tok/s` cold prefill at `5K–13.1K`) with [`ps5_glim_pnp.comp`](../native/app/ps5_glim_pnp.comp) GPU-direct `Q16_0` (`-46.9%`) and column-interleaved `Q4_0` (`-47.1%`) packing (`-76.2%` UMA readback, `0` Head CPU quantization loops), balanced `64`-token short-prompt stages (`1.08–1.16 s` TTFT), and two-ended `128`-token kickoff/drain around `256/512`-token middle batches (`24-byte` `Q4T2` `-99.4%` greedy return / `6,224-byte` `Q4SK` `-99.23%` stochastic & GBNF return).

---

## 2. Single-PS5 2-Bit Hybrid Architecture (`Profile B`, `64K` Context)

* **5-Bank GDDR6 Resident Trunk (`7.9537 GiB`, `0 B/token` SSD Weight Streaming)**:
  * 13 Global Full-Attention blocks (`IQ4_XS`, `561.1 MiB`), 39 SWA-`2048` Attention blocks (`IQ3_XXS`, `1,213.0 MiB`), 8 Edge FFN blocks (`IQ2_S` / `IQ3_XXS`, `1,037.8 MiB`), 44 Middle FFN blocks (`imatrix` `IQ2_XS`, `4,836.3 MiB`), and `output.weight` (`IQ3_XXS`, `491.0 MiB`) fit across 5 Direct-RAM banks (`<= 1.987 GiB` each).
  * `token_embd.weight` (`Q8_0`, `1.331 GiB`) stays on NVMe `O_DIRECT` backed by a `28.2 MiB` Flexible-RAM `ImmutableRowCache` (`96.25%` hit rate).
* **Asymmetric 3:1 ISWA `K = Q8_0 / V = Q4_0` KV Cache**: Caps 39 sliding-window layers at `2,560` ring slots (`39.61 MiB`) and 13 global layers at `338.00 MiB`, requiring **`377.61 MiB` total KV Direct RAM at `64K` context** (`1,148.5 MiB` effective Direct-RAM headroom).
* **Hybrid `Tree-5` Suffix Automaton + 1-Layer `GlimmerEagle1L` (`132.9 MiB`)**: Combines a `0`-VRAM session-wide `Suffix Automaton` with a 1-layer HASS-distilled GPU draft head (`1.13–1.26 ms/step` via indexed shortlist LM Head [`ps5_glim_eagle_lmh_sl.comp`](../native/app/ps5_glim_eagle_lmh_sl.comp)).

---

## 3. Shared Agent Protocol, Sampling & KV Reuse

* **Native ATEM, `response_format` JSON Schema & Speculative GBNF Tool-Calling** ([`glimmer15_atem_protocol.h`](../native/glimmer15/glimmer15_atem_protocol.h)): Separates `to=self` thoughts into `reasoning_content`, parses `<atem:function_calls>` into OpenAI `tool_calls`, compiles OpenAI `response_format` (`json_object` / `json_schema`) directly into ATEM-wrapped JSON Schema GBNF grammars, and runs full `DFlash-2` + `Suffix` speculative tree rejection under active GBNF via `Q4SK` + in-band `FCOL`.
* **Lossless Speculative Sampler, `s1` / `auto` Thought-Budget Router & Loop Escape** ([`glimmer15_loop_and_sampler.h`](../native/glimmer15/glimmer15_loop_and_sampler.h)): Supports `temperature`, `top_p`, `top_k`, `min_p`, and `repeat_penalty` with exact logit softcapping (`20 * tanh(0.196116 * x / 20)`), multi-round lossless tree rejection sampling, `"reasoning_effort"` (`"auto"` / `"none"` / `"low"` / `"medium"` / `"high"`) + `"enable_thinking": false` direct-answer prefill (`1.20 s` visible TTFT), and deterministic N-gram / parrot loop escape.
* **Two-Tier KV Continuation & Symmetric 32-Slot (`8 GiB`) Head/Tail NVMe SSD + `2,048`-Tok `DFlash-2` KV Cache**: Combines `<|eot|>` BPE tokenization caching (`0.4–1.5 ms`), clean Turn-1 start-of-request `ps5_reset_session` (`0.44 s` prefill & `46.7 tok/s` on `13.2K`-token Turn 2 follow-ups), and self-healing `"MGPXSSD1"` / `"MG2TLKV1"` / `"MGDF2KV1"` `Aged-LFU` NVMe SSD prefix + `2,048`-token 5-layer `DFlash-2` KV snapshots across up to 32 agent workspaces (`640 MiB` `128K` state ceiling).

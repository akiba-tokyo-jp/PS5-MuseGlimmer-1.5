# Architecture

`PS5-MuseGlimmer-1.5` runs the 52-layer, 30B-parameter dense Transformer **Muse-Glimmer-1.5-30B** (`hidden_size = 6656`, `intermediate_size = 19968`, `vocab_size = 202048`, `32` Q / `2` KV GQA `head_dim = 128`, sigmoid attention output gate `wqkv_gate`, `inkling2` BPE) natively on PlayStation 5 (`Title PPSA99195`, port `8088`) across two supported operating modes:

1. **Main Mode — Dual-PS5 Full 4.25-Bit (`IQ4_XS`, `28L + 24L`, `128K` Context)**: Splits all 52 layers in lossless `4.25-bit` (`IQ4_XS`) across two PS5 consoles connected via `1GbE` wired Ethernet, paired with the official 5-layer `DFlash-2` block-diffusion drafter (`Dynamic CTree-5`) and Direct-RAM embedding mirrors.
2. **Standalone Mode — Single-PS5 2-Bit Hybrid (`profile_b_resident`, `64K` Context)**: Packs all 52 layers into 5 GDDR6 Direct-RAM suballocation banks (`7.95 GiB`) on a single PS5 using asymmetric `IQ4_XS` / `IQ3_XXS` / `IQ2_S` / `IQ2_XS` quantization and a distilled 1-layer `GlimmerEagle1L` draft head.

![Dual-PS5 Full 4.25-bit Cluster Architecture](dual_ps5_setup.png)

---

## 1. Dual-PS5 Full 4.25-Bit Pipeline (`28L Head + 24L Tail`, `128K` Context)

### Memory Split & Direct-RAM Embedding Mirror
* **PS5 #1 (`Head`, Layers `0–27`, `:8088` HTTP/SSE)**:
  * `6.704 GiB` of pure `IQ4_XS` (`4.25 bpw`) weights transposed in-place into `SOA4` Wave64 tiles.
  * `1.331 GiB` (`1,364 MiB`) full Write-Back Direct-RAM mirror of `token_embd.weight` (`Q8_0`, all `202,048` rows) via `ImmutableRowCache::DirectFileMirror` (gated by a `>= 1,344 MiB` free Direct-RAM floor), achieving `100.00%` RAM hits (`0 B` runtime NVMe reads) while leaving **`2,167.9 MiB` Direct RAM** and **`421.0 MiB` Flexible RAM** free.
* **PS5 #2 (`Tail`, Layers `28–51` + `output.weight` + 5-Layer `DFlash-2`, `:8089` RPC)**:
  * `6.412 GiB` of pure `IQ4_XS` trunk + LM Head weights (`SOA4` tiled).
  * `1.804 GiB` 100% Direct-RAM official **5-Layer `DFlash-2` block-diffusion assistant** (`meta-models/Muse-Glimmer-1.5-30B-assistant`, `"MGDFL251"`).
  * `~886 MiB` (`~131K`-row) Direct-RAM prefix mirror of `token_embd.weight` + `SetBank` cache (`97.37%` hit rate), retaining **`1,166.6 MiB` Direct RAM** and **`392.0 MiB` Flexible RAM** free at `131,072` (`128K`) context.

### RDNA 2 Wave64 Compute & Speculative Execution
* **`1 KiB` LDS 2-Nibble `IQ4NL` `f16vec2` LUT + Cooperative Activation Sharing**: [`ps5_glim_mmv.comp`](../native/app/ps5_glim_mmv.comp), [`ps5_glim_qkvg.comp`](../native/app/ps5_glim_qkvg.comp), and [`ps5_glim_ffn_gu.comp`](../native/app/ps5_glim_ffn_gu.comp) initialize a `256 × uint32_t` (`1 KiB`) LDS lookup table mapping every byte of `IQ4_XS` nibbles directly to an IEEE-754 `f16vec2` pair and share `pk_fp16_pow2_scale`-packed activations across `[2][N_CP][4][64]` double-buffered LDS tiles (`~365 GB/s` effective bandwidth per PS5, `25.54 tok/s` non-speculative `M = 1`).
* **GPU `16×16` Pairwise Selector (`7.53 ms` `DFlash-2`) & Dynamic `CTree-5`**: Tail runs all 5 `DFlash-2` layers plus `mode == 6` (`PAIRWISE_16X16` BF16 codebook transition scorer in [`ps5_glim_dflash2_ops.comp`](../native/app/ps5_glim_dflash2_ops.comp)) in a single Vulkan submit (`7.53 ms` at `B = 4`) and constructs an adaptive 2-branch candidate tree (`split_b in {0, 1, 2}`, `n_b in {1, 2}`) verified in one `_c5` pass (`73–75%` draft acceptance, `0`-ULP greedy equivalence).
* **3-Channel `1GbE` Wire Compression**: Head streams `Q16_0` layer-27 activations (`-46.9%`) and `Q4_0` multi-depth feature taps (`-47.1%`) over persistent `TCP_NODELAY` sockets (`:8089`), while Tail flushes a `24-byte` `Q4T2` (`-99.4%`) Top-2 verification + draft-tree reply before updating local KV/drafter state.

---

## 2. Single-PS5 2-Bit Hybrid Architecture (`Profile B`, `64K` Context)

* **5-Bank GDDR6 Resident Trunk (`7.9537 GiB`, `0 B/token` SSD Weight Streaming)**:
  * 13 Global Full-Attention blocks (`IQ4_XS`, `561.1 MiB`), 39 SWA-`2048` Attention blocks (`IQ3_XXS`, `1,213.0 MiB`), 8 Edge FFN blocks (`IQ2_S` / `IQ3_XXS`, `1,037.8 MiB`), 44 Middle FFN blocks (`imatrix` `IQ2_XS`, `4,836.3 MiB`), and `output.weight` (`IQ3_XXS`, `491.0 MiB`) fit across 5 Direct-RAM banks (`<= 1.987 GiB` each).
  * `token_embd.weight` (`Q8_0`, `1.331 GiB`) stays on NVMe `O_DIRECT` backed by a `28.2 MiB` Flexible-RAM `ImmutableRowCache` (`96.25%` hit rate).
* **Asymmetric 3:1 ISWA `K = Q8_0 / V = Q4_0` KV Cache**: Caps 39 sliding-window layers at `2,560` ring slots (`39.61 MiB`) and 13 global layers at `338.00 MiB`, requiring **`377.61 MiB` total KV Direct RAM at `64K` context** (`1,148.5 MiB` effective Direct-RAM headroom).
* **Hybrid `Tree-5` Suffix Automaton + 1-Layer `GlimmerEagle1L` (`132.9 MiB`)**: Combines a `0`-VRAM session-wide `Suffix Automaton` with a 1-layer HASS-distilled GPU draft head (`1.13–1.26 ms/step` via indexed shortlist LM Head [`ps5_glim_eagle_lmh_sl.comp`](../native/app/ps5_glim_eagle_lmh_sl.comp)).

---

## 3. Shared Agent Protocol, Sampling & KV Reuse

* **Native ATEM & Lazy GBNF Tool-Calling** ([`glimmer15_atem_protocol.h`](../native/glimmer15/glimmer15_atem_protocol.h)): Separates `to=self` thoughts into `reasoning_content`, parses `<atem:function_calls>` into OpenAI `tool_calls`, and keeps GBNF dormant during normal chat (`tool_choice: "auto"`) until a tool-recipient header token is emitted.
* **Softcapped Sampler & Loop Escape** ([`glimmer15_loop_and_sampler.h`](../native/glimmer15/glimmer15_loop_and_sampler.h)): Supports `temperature`, `top_p`, `top_k`, `min_p`, and `repeat_penalty` with exact logit softcapping (`20 * tanh(0.196116 * x / 20)`), prior-turn stale reasoning pruning, and automatic N-gram / parrot loop escape.
* **Two-Tier KV Continuation & Shared Prefix Cache**: Combines `<|eot|>` BPE tokenization caching (`0.5–1.5 ms` on `8K+` prompts), sub-millisecond in-place Live GPU KV continuation across consecutive turns, and Direct/Flexible-RAM + `"MGPXSSD1"` NVMe `O_DIRECT` shared-prefix snapshots across agent sessions.

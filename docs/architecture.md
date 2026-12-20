# Architecture

`PS5-MuseGlimmer-1.5` adapts the dense 52-layer **Muse-Glimmer-1.5-30B** text
backbone (`MuseGlimmerForConditionalGeneration` / `llama.cpp` `muse-glimmer`,
`inkling2` BPE pre-tokenizer) to the PlayStation 5's `16 GiB` unified GDDR6
(`448 GB/s`) + Prospero `O_DIRECT` NVMe architecture under dedicated Title
`PPSA99195` (`:8088`).

## 1. Standalone Profile B Memory & 5-Bank Suballocation Architecture

1. **Zero Runtime SSD Weight Streaming (`730` GPU Tensors = `8,540,197,120 B`)**:
   * **13 Global Full-Attention layers** (`l = 3, 7, ..., 51`, NoPE `theta = 0`): `attn_{q,k,v,gate,output}` quantized to **`IQ4_XS`** (`588,390,400 B`), preserving long-context retrieval and multi-turn tool-call fidelity.
   * **39 Sliding-Window Attention layers** (`W = 2,048`, RoPE `theta = 500,000`): `attn_{q,k,v,gate,output}` quantized to **`IQ3_XXS`** (`1,678,989,312 B`).
   * **8 Edge FFN layers** (`l = 0..3, 48..51`): `ffn_{gate,up}` in **`IQ2_S`** (`681,148,416 B`) and `ffn_down` in **`IQ3_XXS`** (`407,998,464 B`).
   * **44 Middle FFN layers** (`l = 4..47`): `ffn_{gate,up,down}` in Unsloth `imatrix`-guided **`IQ2_XS`** (`5,071,233,024 B`).
   * **Untied LM Head (`output.weight`, `[6656, 202048]`)**: **`IQ3_XXS`** (`514,818,304 B`, well below the `1.987 GiB` RADV single-buffer ceiling) + `313` `F32` RMSNorm / QK-norm tensors (`5,617,664 B`).
   * Packed across **5 Direct-RAM suballocation banks** (`1.935 GiB`, `1.934 GiB`, `1.905 GiB`, `1.700 GiB`, `0.479 GiB`), keeping every `VkDeviceMemory` allocation `< 2.00 GiB`.
2. **NVMe `O_DIRECT` `token_embd.weight` + Flexible-RAM `ImmutableRowCache`**:
   * `token_embd.weight` (`Q8_0`, `1,428,883,456 B`, `7,072 B/row`) is routed via `tensor_buft_overrides` (`^token_embd\.weight$`) to the bounded `O_DIRECT` mapped source reader (`Glimmer15MappedSourceReader`) with a 4-way set-associative `SetBank<7168, 1024, 128, 4, 1024>` (`28.2 MiB` in Flexible RAM), saving `1.33 GiB` of GPU Direct RAM while serving warm vocabulary rows from RAM.

## 2. 3:1 Interleaved Sliding Window `Q8_0` KV Cache

With `32` query heads and `2` KV heads (`head_dim = 128`, `16:1` GQA), each token
occupies `544 B/layer` in `Q8_0` (`LLAMA_ATTN_ROT_DISABLE=1`) with Vulkan Flash
Attention enabled:

* **39 SWA layers**: Ring-buffered at `sliding_window + n_ubatch = 2,560` slots = **`54,312,960 B` (`51.80 MiB`) fixed**, independent of total context length.
* **13 Global layers**: `13 x 544 B = 7,072 B/token`, yielding **`272.80 MiB` total KV cache at `32,768` tokens** and **`493.80 MiB` at `65,536` tokens**.

## 3. Custom RDNA 2 `gfx1013` Wave64 Compute & 4-Wave64 Multi-Matrix Fused Shaders (`< 32 KiB` SQC I-Cache)

* **14 Custom 4-Wave64 (`256`-Thread, `16`-Row/WG) Multi-Matrix Fused Decode & Width-5 Verification Shaders**:
  * **`ps5_glim_qkvg.comp` (`IQ3_XXS` & `IQ4_XS`, `_c1` / `_c5`)**: Fuses `attn_q + attn_k + attn_v + wqkv_gate` (`4096 + 256 + 256 + 4096 = 8,704` rows = `544` exact `16`-row workgroups; `18.7–26.4 KiB` SPIR-V) into 4 contiguous output slabs so downstream `RMS_NORM_MUL_ROPE` and `SIGMOID_MUL` fusions execute with zero `ggml_cont` copy dispatches.
  * **`ps5_glim_ffn_gu.comp` (`IQ2_XS` & `IQ2_S`, `_c1` / `_c5`)**: Fuses `ffn_gate + ffn_up + SwiGLU` (`19,968` rows = `1,248` exact workgroups; `20.4–30.5 KiB` SPIR-V) with 1 shared LDS 2-bit ternary LUT init across 8 matrix rows x 4 Wave64 subgroups, 8-row VMEM preload unrolling, `0%` superblock lane tail waste (`ncols = 6656 = 26` superblocks / `2` = `13` exact iterations), and in-register `silu(gate) * up` (eliminating the `19,968 x N` `ffn_up` intermediate buffer and freeing `+78.7 MiB` Direct RAM).
  * **`ps5_glim_mmv.comp` (`IQ2_XS`, `IQ3_XXS`, `IQ4_XS`, `_c1` / `_c5`)**: 4-Wave64 VMEM-preloaded vector-matrix kernel (`10.3–20.7 KiB` SPIR-V) covering `wo`, `ffn_down`, and `output.weight` across `N = 1..5`.
* **`ps5_rms_norm.comp` (`rms_norm_eq6656`)**: Specializes `ncols == 6656` as `13` scalar registers per thread across a `512`-thread (`8 x Wave64`) workgroup (`27,540 B` / `31,120 B` SPIR-V), eliminating second-pass global memory loads across all `209` RMSNorms per step.
* **`ps5_iq4_xs_vec.comp`, `ps5_iq2_s_vec.comp`, `ps5_iq3_xxs_vec.comp`, & `ps5_iq2_xs_vec.comp`**: Wave64 fallback kernels with 0-LDS SGPR `bitfieldExtract` `kvalues_iq4nl` and 2-bit ternary `iq2s_grid` LUT compression (`10.9–24.9 KiB` SPIR-V).
* **Vulkan Engine & Graph Fusions**: Prewarmed `16,384`-set persistent `VkDescriptorSet` cache, dual-flight `N = 256` GEMM prefill pipeline (`vk_prefill_pipeline`) paired with `32`-token `flash_attn` sub-chunking (preventing `128 MiB` `prealloc_split_k` Direct-RAM bloat at `64K`), consecutive `Qcur`/`Kcur` `RMS_NORM_MUL_ROPE` fusion ordering, monotonic post-`lm_head` softcap elision (`20 * tanh(0.196116 * x / 20)` is strictly increasing), GPU Top-2 `qwen_argmax_m` (`4 KiB/tok` zero-submit `VMOVNTDQA` UMA readback), and single-submit decode command batching (`max_nodes_per_submit = 4096`).

## 4. ATEM Protocol, GBNF Grammar Sampling, Final-Layer Crop, & Session-Wide Width-5 Suffix Automaton

* **Final-Layer Prefill Crop ([`0006-muse-glimmer-15-inkling2-and-prefill-crop.patch`](../patches/llama/0006-muse-glimmer-15-inkling2-and-prefill-crop.patch))**: Crops `cur`, `attn_inp`/`gate`, and `inpSA` via `ggml_get_rows(..., inp_out_ids)` on layer `51` *before* `wo`, FFN, and `output.weight`, avoiding redundant `256`-row projections during prompt prefill.
* **ATEM & GBNF ([`glimmer15_atem_protocol.h`](../native/glimmer15/glimmer15_atem_protocol.h))**: Implements `models/templates/muse-glimmer.jinja` and `common/parsers/muse-glimmer.cpp` in C++, mapping `to=self` thoughts to `reasoning_content`, `<atem:function_calls>` XML invocations to OpenAI `tool_calls`, and optional `tool_choice` schemas to deterministic GBNF grammars (`llama_sampler_init_grammar`).
* **0-VRAM Session-Wide Suffix Automaton (`GlimmerSessionSuffixDrafter`, Width-5) & 2-Layer `64K` Prefix / Live KV Architecture**:
  * **Width-5 Session Suffix Automaton**: Maintains a cross-turn `64K`-token jump-indexed suffix ring in `< 1 MiB` Flexible RAM (`0 B` GPU Direct RAM) pre-seeded with generic ATEM protocol tags and code/JSON syntax idioms, drafting up to 4 continuation tokens (`Width-5` parallel verification across both greedy and GBNF tool-calling modes with $O(1)$ `llama_memory_seq_rm` KV rollback and adaptive cooldown). Zero-shot self-speculative layer-skipping (`2.0%`–`25.7%` measured PS5 acceptance -> net slowdown due to Post-Norm residual drift) and extra MTP heads (untrained in upstream checkpoint and incompatible with the `>= 1,024 MiB` `64K` Direct-RAM safety floor) were empirically evaluated on PS5 hardware and rejected.
  * **Layer 1 — In-Place `64K` Live GPU KV Continuation (`live_kv_tokens_` + SWA-`2048` Ring Snapshot)**: Retains `[prompt + generated]` KV across sequential HTTP requests without calling `llama_memory_clear`, trimming trailing tokens via `llama_memory_seq_rm` in `0.004–0.18 ms` (`0 B` state copy) whenever the `39`-layer SWA-`2048` window (`pmin <= max(0, live_lcp - 2047)`) remains intact, and falling back to an SWA-only (`<= 50 MiB`) ring restore (`qwen_context_swa_seq_restore_and_trim`) while keeping all `13` Global layers (`0 .. 65,535`) in-place in GDDR6 when long `to=self` reasoning blocks are stripped by the client.
  * **Layer 2 — Direct/Flexible-RAM + `"MGPXSSD1"` NVMe `O_DIRECT` Shared-Prefix Cache**: Extracts `<|eot|>`-aligned `rendered_prefix` and universal `rendered_system_prefix` (`system + tools`, even on 1-message Turn-1 agent requests), backs `> 96 MiB` (`~8,000`-token OpenCode `system + 20 tools`) canonical snapshots via pre-faulted anonymous `mmap` in Flexible RAM (`>= 272 MiB` reserve / `>= 268 MiB` post-fault hard floor above the `264 MiB` OS floor, alongside `>= 1,024 MiB` Direct-RAM reserve), persists dirty slots to `16 KiB`-aligned `O_DIRECT` NVMe SSD (`"MGPXSSD1"`), and validates SWA-pruned ISWA restores (`restored_pmin <= max(slot.min_pos, slot.max_pos - 2047)`), cutting brand-new OpenCode session Turn-1 TTFT from `55.6 s` to `813.5 ms` (`68.3x`) and multi-turn TTFT from `58.0 s` to `741.6 ms` (`78.3x`).

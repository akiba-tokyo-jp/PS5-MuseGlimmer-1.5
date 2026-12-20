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

## 3. Custom RDNA 2 `gfx1013` Wave64 Compute Shaders (`< 32 KiB` SQC I-Cache)

* **`ps5_rms_norm.comp` (`rms_norm_eq6656`)**: Specializes `ncols == 6656` as `13` scalar registers per thread across a `512`-thread (`8 x Wave64`) workgroup (`27,540 B` / `31,120 B` SPIR-V), eliminating second-pass global memory loads across all `209` RMSNorms per step.
* **`ps5_iq4_xs_vec.comp`**: Replaces shared-memory `kvalues_iq4nl[16]` initialization and barriers with a 4-word SGPR `bitfieldExtract` LUT (`0xBFAD9881, 0xF6EADDCF, 0x26190D01, 0x71594535`) and hoists `B` loads across `NUM_ROWS = 2` (`10,872 B` / `11,832 B` SPIR-V).
* **`ps5_iq2_s_vec.comp`**: Compresses the 1,024-entry 8-byte `iq2s_grid` (`{0x08, 0x19, 0x2b}` = `{1, 3, 7}` magnitudes) into `uint ps5_iq2s_packed32[512]` (2-bit ternary codes decoded losslessly via `8 + 17*t + (t >> 1)`), shrinking SPIR-V from `44.1 KiB` down to `23,820 B` / `24,764 B`.
* **`ps5_iq3_xxs_vec.comp` & `ps5_iq2_xs_vec.comp`**: Hoist multi-column `B` loads outside the output-row loop for single-token decode and Width-4 PLD batch verification (`15,980 B`–`24,908 B` SPIR-V).

## 4. ATEM Protocol, GBNF Grammar Sampling, Final-Layer Crop, & Width-4 PLD

* **Final-Layer Prefill Crop ([`0006-muse-glimmer-15-inkling2-and-prefill-crop.patch`](../patches/llama/0006-muse-glimmer-15-inkling2-and-prefill-crop.patch))**: Crops `cur`, `attn_inp`, and `inpSA` via `ggml_get_rows(..., inp_out_ids)` on layer `51` *before* `wqkv_gate`, `wo`, FFN, and `output.weight`, avoiding redundant `512`-row projections during prompt prefill.
* **ATEM & GBNF ([`glimmer15_atem_protocol.h`](../native/glimmer15/glimmer15_atem_protocol.h))**: Implements `models/templates/muse-glimmer.jinja` and `common/parsers/muse-glimmer.cpp` in C++, mapping `to=self` thoughts to `reasoning_content`, `<atem:function_calls>` XML invocations to OpenAI `tool_calls`, and optional `tool_choice` schemas to deterministic GBNF grammars (`llama_sampler_init_grammar`).
* **0-VRAM 2-Way `131K` `8/12/16-gram` Width-4 PLD & `"MGPXSSD1"` Prefix Store**: Drafts up to 3 continuation tokens (`Width-4` target batch verification with $O(1)$ `llama_memory_seq_rm` KV rollback on mismatch) using `8.0 MiB` CPU tables (`0 B` GPU Direct RAM) and persists `<|eot|>` turn boundaries to `16 KiB`-aligned `O_DIRECT` SSD prefix snapshots (`"MGPXSSD1"`).

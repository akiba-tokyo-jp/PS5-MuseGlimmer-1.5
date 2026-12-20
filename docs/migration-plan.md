# Migration Plan (`PS5-Qwen4` -> `PS5-MuseGlimmer-1.5`)

`PS5-MuseGlimmer-1.5` migrates the PS5 native inference stack from sparse MoE
`Qwen4-35B-A3B` (`PPSA99194`, `:8087`, `~75.7 GiB` SSD package) to dense
52-layer `Muse-Glimmer-1.5-30B` (`PPSA99195`, `:8088`, **standalone Profile B
`~9.8–10.0 GiB` total SSD footprint**):

| Subsystem | `PS5-Qwen4` (`PPSA99194`, `:8087`) | `PS5-MuseGlimmer-1.5` (`PPSA99195`, `:8088`) |
| --- | --- | --- |
| Architecture & GGUF pre-tokenizer | 40-layer 3:1 GDN + QSA MoE (`256` experts, top-8), `"qwen4"` | 52-layer 3:1 SWA (`W = 2048`) + Global Full-Attn dense (`32/2` GQA, `wqkv_gate`), `"inkling2"` |
| Weight residency & SSD footprint | `2.35 GiB` resident + `16.88 GiB` `Q4_0` MoE + `38.15 GiB` PLE (`~75.7 GiB`) | **100% resident 52-layer trunk (`7.95 GiB`, 5 banks) + `1.33 GiB` SSD `Q8_0` `token_embd` (`~9.8 GiB` total)** |
| Runtime NVMe streaming per decode token | Cold MoE expert + PLE reads on cache miss | **`0 B/token`** across all 52 layers + `output.weight` |
| Flexible-RAM `ImmutableRowCache` | `256 B` PLE + `4,096 B` `BF16` `token_embd` rows | **`7,072 B` `Q8_0` (`13,312 B` `BF16`) `6,656`-dim `token_embd` rows (`28.2 MiB`)** |
| Custom `gfx1013` Wave64 shaders | `rms_norm` (`2048/2560`), `q8_0/q4_0/q2_k/q2_0`, GDN kernels (`30` main) | Adds **`rms_norm_eq6656`** (`13 x 512` VGPR) + **`iq4_xs`, `iq3_xxs`, `iq2_s` (2-bit ternary LUT), `iq2_xs`** (`38` main, all decode `< 32 KiB`) |
| Speculative / multi-token decode | 1-layer neural `blk.40` MTP + 2-way `131K` N-gram PLD | **0-VRAM 2-way `131K` `8/12/16-gram` standalone Width-4 PLD** (`$O(1)$` `llama_memory_seq_rm` KV rollback) |
| Agent protocol & constrained tool calls | ChatML `<think>` + `<tool_call>` | **Native ATEM (`to=self` + `<atem:function_calls>`) + deterministic GBNF grammar sampling** |
| Cache & title namespaces | `PPSA99194`, `:8087`, `"Q4MOER01"`, `"Q4PXSSD1"` | **`PPSA99195`, `:8088`, `"MGEMQ801"`, `"MGPXSSD1"`** |

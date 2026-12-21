# Project status

Status date: **2026-12-21**. Both **offline host verification (`37 / 37` tests across 8 suites, `PS5_operations = 0`)** and **live PlayStation 5 hardware qualification of cumulative Stage A/B/C + Plan 1 (arbitrary-length `<= 32`-token `flash_attn` sub-chunking + `64x32` `v_pk_fma_f16` `SOA4` medium GEMM) + Plan 2 (`16 KiB` L0/GL2 pre-decoded `IQ2_XS/IQ2_S/IQ3_XXS` GPU `LutBuf4` + `IQ2_S` VGPR sign packing shrinking all 30 custom Glimmer shaders to `5.1–23.6 KiB`) + Plan 4 (`head4_` 4-gram identifier priority index + 0-VRAM Unified-KV 3-sequence `{0, 1, 2}` `Tree-5` speculative verification + `phase_flipped` `gf_res_prev` invalidation) (`Title PPSA99195`, `:8088`, `n_ctx = 65,536`, `n_ubatch = 256`, `profile_b_resident`)** — including end-to-end 4-stage **OpenCode** CLI multi-turn, fresh-session shared-prefix, and `read` tool-execution verification — are **complete**.

Committed console execution and deployment flags in [`config/development.json`](../config/development.json) remain disabled (`false`), and zero CI / GitHub Actions workflows exist. The sanitized, IP-free/path-free live console benchmark receipt is recorded in [`docs/qualification-profile-b-resident.json`](qualification-profile-b-resident.json).

## Qualified PS5 configuration & artifacts

| Area | Qualified build / live hardware contract |
| --- | --- |
| Target title / isolation | Dedicated PS5 Home Screen title **`PPSA99195`** (`PS5 Muse Glimmer 1.5 (30B)`), port **`8088`**, runtime `/app0/glimmer15-runtime`, default **`context_tokens = 65,536` (`64K`)**, completely isolated from `PPSA99194` (`:8087`) and `PPSA99191` (`:8086`) |
| Model & imatrix pins | `meta-models/Muse-Glimmer-1.5-30B` (`4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`, Apache-2.0) + `unsloth/Muse-Glimmer-1.5-30B-GGUF` (`ed6648bec6218743a833b54606b4ab8a6fce0d87`, `imatrix_unsloth.gguf_file`, `13,422,912 B`, `sha256: 154313c14878098a17c43e6a2b014847cb95671c6fe892865c07a0944ca92138`) |
| Packed Profile B splits | 4 GGUF v3 splits totaling **`9,982,204,992 B` (`9.2967 GiB`)** (`731` tensors: `730` GDDR6 Direct-RAM resident trunk tensors = `8,540,197,120 B` + `1` NVMe `Q8_0` `token_embd.weight` = `1,428,883,456 B`) |
| Runtime lineage | `akiba-tokyo-jp/PS5-Qwen4` (`5e237873a4201d13484e282cd5aff0d0af4ea354`) & `akiba-tokyo-jp/PS5-Qwen-Flash-Next` (`33121b844490304ec308f8e9d62b0cdb009335ec`) |
| Driver pin | `akiba-tokyo-jp/PS5-Vulkan-Inference` (`9c4bcc0e56b4473007485488831e12e3cc5ac7d3`, `cumulative-compute-gl2-cache-fastwait`, 673 lossless RADV driver tables audited, `f5f3af5d64acb451f3eafafa42ae934eb93975bb4d7e75fb33bac4c2c6c83f01`) |
| Signed SELF (`profile_b_resident`) | `eboot-glimmer15_iq_hybrid_q8kv_swa2048_ub512_wave64.bin` (`18,949,146 B`, `sha256: 0bc5732d6da1f83136956b4c513d2cfdc657d3fd07f3380194f9b137f406096f`, `self_inspect_ok = true`, 38 base + 30 custom Glimmer fused/GEMM shaders `5.1–23.6 KiB <= 32 KiB` SQC I-cache) |
| Resident GPU trunk (5 banks + `SOA4` + `LutBuf4`) | `730` tensors = **`8,540,197,120 B` (`7.9537 GiB`)** across 5 Direct-RAM banks (`<= 1.987 GiB` each) + `16 KiB` persistent GPU `IQ2/IQ3` LUT buffer; `417` quantized matrices (`8,534,579,456 B`) transposed in-place into 16B-aligned `SOA4` Wave64 tiles in **`600.4 ms` (`14.22 GiB/s`, `0 B` extra VRAM)** |
| SSD `token_embd.weight` | `1` tensor (`Q8_0`, `[6656, 202048]`, `7,072 B/row`) = **`1,428,883,456 B` (`1.3308 GiB`)**, `"MGEMQ801"`, backed by `28.2 MiB` Flexible-RAM `ImmutableRowCache` (`93.35%` measured live hit rate) |
| 3:1 ISWA `K=Q8_0, V=Q4_0` KV cache | `39` SWA layers (`W = 2048`, `2,560` ring slots = `41,533,440 B` fixed) + `13` Global layers (`5,408 B/tok`) = **`395,952,128 B` (`377.61 MiB`) at `64K`** (`-116.19 MiB` vs symmetric `Q8_0` `493.80 MiB`; `208.61 MiB` at `32K`) |
| Live PS5 memory headroom (`64K` active) | **`1,491.94 MiB` raw free Direct RAM (`1,517.94 MiB` effective `>= 1,024 MiB` floor; `1,311.94 MiB` raw free / `1,503.94 MiB` effective while holding a `7,968`-token OpenCode shared `system+tools` prefix directly in Direct RAM)** and **`394.00 MiB` free Flexible RAM (`>= 264 MiB` floor)** |

## Measured PlayStation 5 throughput (`n_ctx = 65,536` (`64K`), `n_ubatch = 256`, `kv_type = q8_0_q4_0`, `temperature = 0.0`)

| Benchmark suite | Prompt / output tokens | Measured throughput | Highlights |
| --- | :---: | :---: | --- |
| Cold prompt prefill (`PF512`, `n_ubatch = 256`) | `1,388` prompt / `92` gen | **`154.38` (cold cache) / `165.80 tok/s` (warm)** | `64x32` + `128x128` `SOA4` GEMM + `<= 32`-tok `flash_attn` sub-chunks (`+6.9%` cold vs Stage C), `28.32 tok/s` decode, needle (`1323`) |
| Cold prompt prefill (`PF2K`, `n_ubatch = 256`) | `4,998` prompt / `98` gen | **`157.83 tok/s` prefill** | `31,666.7 ms` prefill (`+3.2%` over `152.91`), `25.60 tok/s` decode, exact needle (`2309`) |
| Cold prompt prefill (`PF4K`, `n_ubatch = 256`) | `10,183` prompt / `95` gen | **`149.11 tok/s` prefill** | `68,290.9 ms` prefill (`+2.3%` over `145.76`), `29.69 tok/s` decode, exact needle (`3737`) |
| Japanese SSE streaming Turn 1 | `278` prompt / `320` gen | **`28.83 tok/s` decode** | **`+10.2%` over `26.15` baseline**, `2,577.8 ms` TTFT (`-11.1%` vs Stage C), `3.13 ms` 1-pass tokenize |
| Japanese SSE multi-turn Turn 2 (live GPU KV hit) | `459` prompt (`276` reused) / `169` gen | **`27.33 tok/s` decode** | **`+13.7%` over `24.05` baseline**, `2,051.4 ms` TTFT (`-14.8%` vs Stage C), `0.32 ms` in-place live GPU KV trim (`hit_kind = 3`) |
| English technical analysis sustained decode | `243` prompt / `640` gen | **`23.95 tok/s` decode** | **`+12.3%` over `21.33` baseline**, `2,430.3 ms` prefill (`-12.2%` vs Stage C), `0 B/token` runtime SSD trunk reads |
| Native ATEM `to=self` reasoning (`enable_thinking: true`) | `226` prompt / `896` gen | **`25.96 tok/s` decode** | **`+15.1%` over `22.55` baseline**, dedicated `reasoning_content` channel separation |
| 3-Seq `Tree-5` Suffix Automaton JSON patch & `_c5` probe | `539` prompt / `360` gen | **`48.00` (Bench 5) / `58.80 tok/s` (peak `_c5`)** | `97.33%` acceptance (`255 / 262`) on Bench 5; **`84.26 ms/pass` (`58.80 tok/s`)** peak 5-column `_c5` linear verification |
| ATEM + GBNF agent tool call (Turn 1 SSE, `required`) | `615` prompt / `70` gen | **`29.30 tok/s` decode** | **`+9.4%` over `26.78` (`+42.3%` over initial baseline)**, GBNF + 3-Seq `Tree-5` `head4_` Suffix Automaton |
| ATEM + GBNF agent tool synthesis (Turn 2, `auto`) | `781` prompt (`684` reused) / `95` gen | **`24.06 tok/s` decode** | **`+12.6%` over `21.38`**, `684 / 781` in-place GPU KV + `<|eot|>` BPE reused (`2.43 ms` tokenize) |
| OpenCode `8.3K`-token `read` tool loop (`config/app.json`) | `8,307` prompt (`8,032` reused) / `51` gen | **`23.86 tok/s` decode** | `0.15 ms` in-place GPU KV trim (`hit_kind = 3`), `2,440.4 ms` tail prefill (`-14.8%`), `77.5%` `Tree-5` acceptance + live `tree_branch_rescue` |
| OpenCode `8.2K`-token `--continue` & `--archived` sessions | `8,247` prompt (`7,968–7,996` reused) | **`23.12 tok/s` / `13.68 s` wall** | `47.48 ms` Direct-RAM shared-prefix restore (`2,482.9 ms` prefill `-15.5%`) & `0.32 ms` live KV hit (`13.68 s` vs `26.51 s` Stage C wall) |

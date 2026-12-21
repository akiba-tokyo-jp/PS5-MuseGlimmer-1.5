# Project status

Status date: **2026-12-21**. Both **offline host verification (`38 / 38` tests across 8 suites, `PS5_operations = 0`)** and **live PlayStation 5 hardware qualification of cumulative Stage A/B/C + Plan 1/2/4 + 1-Layer GPU-Resident HASS-Distilled `GlimmerEagle1L` (`"MGEAG1L1"`, `127.49 MiB` `SOA4` payload / `132.88 MiB` total Direct RAM, `ps5_glim_eagle_lmh_sl.comp` `8,192`-group + session-dynamic shortlist LM head at `1.26–1.30 ms/step`, generation-tagged `SWA-1024` `FP16` KV ring, and `_c2`/`_c3` Wave64 verification pipelines across 53 custom Glimmer SPIR-V shaders `5.1–23.9 KiB <= 32 KiB`) (`Title PPSA99195`, `:8088`, `n_ctx = 65,536`, `n_ubatch = 512`, `profile_b_resident`)** — including end-to-end **OpenCode** CLI `21,050`-token multi-turn autonomous `Grep`/`Read`/`Glob` tool-execution verification (`11 / 11` turns, `0` errors, `20,756`-token `0.13 ms` live GPU KV reuse) — are **complete**.

Committed console execution and deployment flags in [`config/development.json`](../config/development.json) remain disabled (`false`), and zero CI / GitHub Actions workflows exist. The sanitized, IP-free/path-free live console benchmark receipt is recorded in [`docs/qualification-profile-b-resident.json`](qualification-profile-b-resident.json).

## Qualified PS5 configuration & artifacts

| Area | Qualified build / live hardware contract |
| --- | --- |
| Target title / isolation | Dedicated PS5 Home Screen title **`PPSA99195`** (`PS5 Muse Glimmer 1.5 (30B)`), port **`8088`**, runtime `/app0/glimmer15-runtime`, default **`context_tokens = 65,536` (`64K`)**, completely isolated from `PPSA99194` (`:8087`) and `PPSA99191` (`:8086`) |
| Model & imatrix pins | `meta-models/Muse-Glimmer-1.5-30B` (`4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`, Apache-2.0) + `unsloth/Muse-Glimmer-1.5-30B-GGUF` (`ed6648bec6218743a833b54606b4ab8a6fce0d87`, `imatrix_unsloth.gguf_file`, `13,422,912 B`, `sha256: 154313c14878098a17c43e6a2b014847cb95671c6fe892865c07a0944ca92138`) |
| Packed Profile B splits | 4 GGUF v3 splits totaling **`9,982,204,992 B` (`9.2967 GiB`)** (`731` tensors: `730` GDDR6 Direct-RAM resident trunk tensors = `8,540,197,120 B` + `1` NVMe `Q8_0` `token_embd.weight` = `1,428,883,456 B`) |
| Runtime lineage | `akiba-tokyo-jp/PS5-Qwen4` (`5e237873a4201d13484e282cd5aff0d0af4ea354`) & `akiba-tokyo-jp/PS5-Qwen-Flash-Next` (`33121b844490304ec308f8e9d62b0cdb009335ec`) |
| Driver pin | `akiba-tokyo-jp/PS5-Vulkan-Inference` (`9c4bcc0e56b4473007485488831e12e3cc5ac7d3`, `cumulative-compute-gl2-cache-fastwait`, 673 lossless RADV driver tables audited, `f5f3af5d64acb451f3eafafa42ae934eb93975bb4d7e75fb33bac4c2c6c83f01`) |
| Signed SELF (`profile_b_resident`) | `eboot-glimmer15_iq_hybrid_q8kv_swa2048_ub512_wave64.bin` (`19,425,002 B`, `sha256: c7f439d724daf156c6f7a7f58d4ab8fb40d076d8898f8e54256731862405f65a`, `self_inspect_ok = true`, 38 base + 53 custom Glimmer fused/GEMM/Eagle shaders `5.1–23.9 KiB <= 32 KiB` SQC I-cache) |
| GPU-Resident `GlimmerEagle1L` draft head | Optional `"MGEAG1L1"` `glimmer15-eagle1l.bin` (`133,684,224 B` = `4,096 B` header + `127.49 MiB` 22-tensor `SOA4` `IQ3_XXS`/`IQ2_XS`/`F32` payload; `139,332,608 B` = **`132.88 MiB`** total Direct RAM incl. tap/KV/work buffers; **`1.26–1.30 ms/step`**, `47.95%` novel-token acceptance) |
| Resident GPU trunk (5 banks + `SOA4` + `LutBuf4`) | `730` tensors = **`8,540,197,120 B` (`7.9537 GiB`)** across 5 Direct-RAM banks (`<= 1.987 GiB` each) + `16 KiB` persistent GPU `IQ2/IQ3` LUT buffer; `417` quantized matrices (`8,534,579,456 B`) transposed in-place into 16B-aligned `SOA4` Wave64 tiles in **`597.5 ms` (`14.28 GiB/s`, `0 B` extra VRAM)** |
| SSD `token_embd.weight` | `1` tensor (`Q8_0`, `[6656, 202048]`, `7,072 B/row`) = **`1,428,883,456 B` (`1.3308 GiB`)**, `"MGEMQ801"`, backed by `28.2 MiB` Flexible-RAM `ImmutableRowCache` (`94.15%` measured live hit rate) |
| 3:1 ISWA `K=Q8_0, V=Q4_0` KV cache | `39` SWA layers (`W = 2048`, `2,560` ring slots = `41,533,440 B` fixed) + `13` Global layers (`5,408 B/tok`) = **`395,952,128 B` (`377.61 MiB`) at `64K`** (`-116.19 MiB` vs symmetric `Q8_0` `493.80 MiB`; `208.61 MiB` at `32K`) |
| Live PS5 memory headroom (`64K`, `ub512`, `Eagle1L`) | **`1,118.50 MiB` raw free Direct RAM (`1,144.50 MiB` effective `>= 1,024 MiB` floor; `1,032.50 MiB` raw free / `1,130.50 MiB` effective across `21,050`-token OpenCode multi-tool serving while holding a `7,968`-token shared prefix in Direct RAM)** and **`394.00 MiB` (`362.00 MiB` at `21K` OpenCode) free Flexible RAM (`>= 264 MiB` floor)** |

## Measured PlayStation 5 throughput (`n_ctx = 65,536` (`64K`), `n_ubatch = 512`, `kv_type = q8_0_q4_0`, `GlimmerEagle1L` active, `temperature = 0.0`)

| Benchmark suite | Prompt / output tokens | Measured throughput | Highlights |
| --- | :---: | :---: | --- |
| Cold prompt prefill (`PF512`, `n_ubatch = 512`) | `1,388` prompt / `67` gen | **`164.69 tok/s` prefill** | Unsplit `512+512+364` `SOA4` GEMM (`8,428.2 ms`, **`+14.0%` over Stage C `144.44`**), `25.84 tok/s` decode, needle (`1323`) |
| Cold prompt prefill (`PF2K`, `n_ubatch = 512`) | `4,998` prompt / `94` gen | **`162.17 tok/s` prefill** | `30,819.2 ms` prefill (`+6.1%` over `152.91`), `25.94 tok/s` decode, exact needle (`2309`) |
| Cold prompt prefill (`PF4K`, `n_ubatch = 512`) | `10,183` prompt / `97` gen | **`152.80 tok/s` prefill** | `66,642.7 ms` prefill (`-2.01 s` faster vs Stage C), `29.12 tok/s` decode, exact needle (`3737`) |
| Japanese SSE streaming Turn 1 (`GlimmerEagle1L`) | `278` prompt / `320` gen | **`30.37 tok/s` decode** | **`+5.2%` faster than pre-Eagle `28.86 tok/s` (`> 30 tok/s`)**, `2,041.2 ms` TTFT |
| Japanese SSE multi-turn Turn 2 (live GPU KV hit) | `456` prompt (`276` reused) / `166` gen | **`25.73 tok/s` decode** | **`1,711.1 ms` TTFT (`-76.1 ms` faster vs pre-Eagle `1,787.2 ms`)**, `0.27 ms` in-place live GPU KV trim (`hit_kind = 3`) |
| English technical analysis sustained decode | `243` prompt / `640` gen | **`24.07 tok/s` decode** | **`1,993.9 ms` prefill (`-14.0 ms` vs pre-Eagle)**, `0 B/token` runtime SSD trunk reads |
| Native ATEM `to=self` reasoning (`enable_thinking: true`) | `226` prompt / `896` gen | **`27.66 tok/s` decode** | **`+6.8%` faster than pre-Eagle `25.90 tok/s` (`+22.7%` vs Stage C)**, dedicated `reasoning_content` channel separation |
| Hybrid Suffix `Tree-5` + `Eagle1L` JSON patch & `_c5` probe | `539` prompt / `360` gen | **`48.40` (Bench 5) / `58.80 tok/s` (peak `_c5`)** | `97.71%` suffix acceptance (`256 / 262`), `3,446.2 ms` prefill; **`84.26 ms/pass`** peak `_c5` |
| ATEM + GBNF agent tool call (Turn 1 SSE, `required`) | `615` prompt / `70` gen | **`30.43 tok/s` decode** | **`+4.4%` faster than pre-Eagle `29.15 tok/s` (`> 30 tok/s`)**, GBNF + hybrid Suffix/Eagle1L `_c2/_c3` |
| ATEM + GBNF agent tool synthesis (Turn 2, `auto`) | `781` prompt (`684` reused) / `95` gen | **`25.69 tok/s` decode** | **`+6.7%` faster than pre-Eagle `24.07 tok/s`**, `930.0 ms` `97`-tok prefill, `684 / 781` live GPU KV (`0.12 ms`) reused |
| OpenCode `21,050`-token autonomous `Grep`/`Read`/`Glob` loop | `21,010` prompt (`20,756` reused) / `11` turns | **`0.13 ms` KV trim / `0` errors** | `3.58 ms` `21K` BPE tokenize, `2,159.1 ms` tool-delta prefill, `434 / 919` (`47.2%`) Eagle + `68.27%` combined speculative hits |
| OpenCode `8.5K` `--continue` & `8.0K` `--archived` sessions | `8,464` / `8,041` prompt (`8,420` / `7,968` reused) | **`575.5 ms` / `905.9 ms` prefill** | **`582.1 ms` `--continue` TTFT (`-80.4%` prefill vs Stage C)** & **`910.0 ms` fresh-session TTFT** |

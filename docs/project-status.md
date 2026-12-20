# Project status

Status date: **2026-12-21**. Both **offline host verification (`33 / 33` tests across 8 suites, `PS5_operations = 0`)** and **live PlayStation 5 hardware qualification of the Phase 1+2+3-B fused runtime + direct-VGPR unrolled `_c5` / dual-LDS VOP3 `_c1` Wave64 shaders + 0-VRAM Unified-KV `Tree-5` speculative verification + `<|eot|>` Prefix BPE Cache + 2-layer `64K` Live GPU KV Continuation & Flexible/SSD Shared-Prefix Cache (`Title PPSA99195`, `:8088`, `n_ctx = 65,536`, `n_ubatch = 256`, `profile_b_resident`)** — including `276.1 ms` multi-turn & `522.1 ms` brand-new-session **OpenCode** Desktop/CLI coding-agent TTFT — are **complete**.

Committed console execution and deployment flags in [`config/development.json`](../config/development.json) remain disabled (`false`), and zero CI / GitHub Actions workflows exist. The sanitized, IP-free/path-free live console benchmark receipt is recorded in [`docs/qualification-profile-b-resident.json`](qualification-profile-b-resident.json).

## Qualified PS5 configuration & artifacts

| Area | Qualified build / live hardware contract |
| --- | --- |
| Target title / isolation | Dedicated PS5 Home Screen title **`PPSA99195`** (`PS5 Muse Glimmer 1.5 (30B)`), port **`8088`**, runtime `/app0/glimmer15-runtime`, default **`context_tokens = 65,536` (`64K`)**, completely isolated from `PPSA99194` (`:8087`) and `PPSA99191` (`:8086`) |
| Model & imatrix pins | `meta-models/Muse-Glimmer-1.5-30B` (`4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`, Apache-2.0) + `unsloth/Muse-Glimmer-1.5-30B-GGUF` (`ed6648bec6218743a833b54606b4ab8a6fce0d87`, `imatrix_unsloth.gguf_file`, `13,422,912 B`, `sha256: 154313c14878098a17c43e6a2b014847cb95671c6fe892865c07a0944ca92138`) |
| Packed Profile B splits | 4 GGUF v3 splits totaling **`9,982,204,992 B` (`9.2967 GiB`)** (`731` tensors: `730` GDDR6 Direct-RAM resident trunk tensors = `8,540,197,120 B` + `1` NVMe `Q8_0` `token_embd.weight` = `1,428,883,456 B`) |
| Runtime lineage | `akiba-tokyo-jp/PS5-Qwen4` (`5e237873a4201d13484e282cd5aff0d0af4ea354`) & `akiba-tokyo-jp/PS5-Qwen-Flash-Next` (`33121b844490304ec308f8e9d62b0cdb009335ec`) |
| Driver pin | `akiba-tokyo-jp/PS5-Vulkan-Inference` (`9c4bcc0e56b4473007485488831e12e3cc5ac7d3`, `cumulative-compute-gl2-cache-fastwait`, 673 lossless RADV driver tables audited, `f5f3af5d64acb451f3eafafa42ae934eb93975bb4d7e75fb33bac4c2c6c83f01`) |
| Signed SELF (`profile_b_resident`) | `eboot-glimmer15_iq_hybrid_q8kv_swa2048_ub512_wave64.bin` (`18,712,202 B`, `sha256: 851b505de64781a7c8d34b2149e2950ca122f8231218446f21ab9305c6809c7a`, `self_inspect_ok = true`, 38 base + 14 custom 4-Wave64 fused shaders `12.7–31.2 KiB <= 32 KiB` SQC I-cache) |
| Resident GPU trunk (5 banks) | `730` tensors = **`8,540,197,120 B` (`7.9537 GiB`)** across 5 Direct-RAM suballocation banks (`2,077,405,184 B`, `2,076,951,552 B`, `2,045,376,512 B`, `1,825,645,568 B`, `514,818,304 B`; every bank `<= 1.987 GiB` < `2.00 GiB`) |
| SSD `token_embd.weight` | `1` tensor (`Q8_0`, `[6656, 202048]`, `7,072 B/row`) = **`1,428,883,456 B` (`1.3308 GiB`)**, `"MGEMQ801"`, backed by `28.2 MiB` Flexible-RAM `ImmutableRowCache` (`93.50%` measured live hit rate across full qualification) |
| 3:1 ISWA `Q8_0` KV cache | `39` SWA layers (`W = 2048`, `2,560` ring slots = `54,312,960 B` fixed) + `13` Global layers (`7,072 B/tok`) = **`517,783,552 B` (`493.80 MiB`) at `64K`** (`272.80 MiB` at `32K`) |
| Live PS5 memory headroom (`64K` active) | **`1,076.12 MiB` free Direct RAM (`1,112.12 MiB` effective with `36.0 MiB` reclaimable prefix slots >= `1,024 MiB` floor; `1,110.12 MiB` effective / `1,034.12 MiB` raw free under `8.3K`-token OpenCode tool-calling serving)** and **`395.00 MiB` free Flexible RAM (`299.00 MiB` free while holding an active `96.0 MiB` / `7,968`-token OpenCode shared prefix >= `264 MiB` floor)** |

## Measured PlayStation 5 throughput (`n_ctx = 65,536` (`64K`), `n_ubatch = 256`, `temperature = 0.0`)

| Benchmark suite | Prompt / output tokens | Measured throughput | Highlights |
| --- | :---: | :---: | --- |
| Cold prompt prefill (`PF512`, `n_ubatch = 256`) | `1,388` prompt / `67` gen | **`152.65 tok/s` prefill** | `9,092.9 ms` prefill (`+25.3%`), `24.85 tok/s` decode, exact needle (`1323`) |
| Cold prompt prefill (`PF2K`, `n_ubatch = 256`) | `4,998` prompt / `55` gen | **`152.91 tok/s` prefill** | `32,686.4 ms` prefill (`+25.8%`), `26.48 tok/s` decode, exact needle (`2309`) |
| Cold prompt prefill (`PF4K`, `n_ubatch = 256`) | `10,183` prompt / `97` gen | **`145.76 tok/s` prefill** | `69,861.9 ms` prefill (`+25.0%`), `23.28 tok/s` decode, exact needle (`3737`) |
| Japanese SSE streaming Turn 1 | `278` prompt / `320` gen | **`26.15 tok/s` decode** | `2,273.1 ms` client TTFT, `3.42 ms` 1-pass tokenize, clean ATEM SSE recipient stripping |
| Japanese SSE multi-turn Turn 2 (live GPU KV hit) | `563` prompt (`276` reused) / `192` gen | **`24.05 tok/s` decode** | `0.25 ms` in-place live GPU KV trim (`hit_kind = 3`), `2.78 ms` `<|eot|>` BPE cache tokenize |
| English technical analysis sustained decode | `243` prompt / `640` gen | **`21.33 tok/s` decode** | `2,088.8 ms` prefill, `1.80 ms` 1-pass tokenize, `0 B/token` runtime SSD trunk reads |
| Native ATEM `to=self` reasoning (`enable_thinking: true`) | `226` prompt / `896` gen | **`22.55 tok/s` decode** | Dedicated `reasoning_content` channel separation, `1.79 ms` 1-pass tokenize |
| Width-5 / `Tree-5` Suffix Automaton JSON patch | `539` prompt / `360` gen | **`46.17 tok/s` decode** | **`+36.6%` over initial baseline (`+10.6%` over prior `41.75`)** (`97.36%` acceptance: `258 / 265`) |
| ATEM + GBNF agent tool call (Turn 1 SSE, `required`) | `615` prompt / `70` gen | **`26.78 tok/s` decode** | **`+30.1%` over initial baseline**, GBNF + Width-5 Suffix Automaton, structured `tool_calls` |
| ATEM + GBNF agent tool synthesis (Turn 2, `auto`) | `781` prompt (`684` reused) / `101` gen | **`21.38 tok/s` decode** | **`867.0 ms` TTFT (`6.35x` faster vs `5,504.4 ms`)**, `684 / 781` KV + `<|eot|>` BPE reused (`2.44 ms` tokenize) |
| OpenCode `8.0K`-token multi-turn (`--continue`) | `8,048` prompt (`8,028` reused) / `20` gen | **`276.1 ms` TTFT** | **`210.1x` faster TTFT** (`1.8 µs` in-place GPU KV trim + `1.43 ms` `<|eot|>` BPE cache vs `58.0 s`) |
| OpenCode `8.0K`-token brand-new session Turn 1 | `8,007` prompt (`7,968`+ reused) / `21` gen | **`522.1 ms` TTFT** | **`106.5x` faster Turn-1 TTFT** (`0.54 ms` `<|eot|>` BPE cache + shared `system+tools` KV reuse vs `55.6 s`) |

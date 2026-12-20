# Project status

Status date: **2026-12-20**. Both **offline host verification (`31 / 31` tests across 8 suites, `PS5_operations = 0`)** and **live PlayStation 5 hardware qualification of the Phase 1+2+3-B fused runtime at `65,536` (`64K`) context (`Title PPSA99195`, `:8088`, `n_ctx = 65,536`, `n_ubatch = 256`, `profile_b_resident`)** — including end-to-end **OpenCode** Desktop/CLI coding-agent tool execution — are **complete**.

Committed console execution and deployment flags in [`config/development.json`](../config/development.json) remain disabled (`false`), and zero CI / GitHub Actions workflows exist. The sanitized, IP-free/path-free live console benchmark receipt is recorded in [`docs/qualification-profile-b-resident.json`](qualification-profile-b-resident.json).

## Qualified PS5 configuration & artifacts

| Area | Qualified build / live hardware contract |
| --- | --- |
| Target title / isolation | Dedicated PS5 Home Screen title **`PPSA99195`** (`PS5 Muse Glimmer 1.5 (30B)`), port **`8088`**, runtime `/app0/glimmer15-runtime`, default **`context_tokens = 65,536` (`64K`)**, completely isolated from `PPSA99194` (`:8087`) and `PPSA99191` (`:8086`) |
| Model & imatrix pins | `meta-models/Muse-Glimmer-1.5-30B` (`4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`, Apache-2.0) + `unsloth/Muse-Glimmer-1.5-30B-GGUF` (`ed6648bec6218743a833b54606b4ab8a6fce0d87`, `imatrix_unsloth.gguf_file`, `13,422,912 B`, `sha256: 154313c14878098a17c43e6a2b014847cb95671c6fe892865c07a0944ca92138`) |
| Packed Profile B splits | 4 GGUF v3 splits totaling **`9,982,204,992 B` (`9.2967 GiB`)** (`731` tensors: `730` GDDR6 Direct-RAM resident trunk tensors = `8,540,197,120 B` + `1` NVMe `Q8_0` `token_embd.weight` = `1,428,883,456 B`) |
| Runtime lineage | `akiba-tokyo-jp/PS5-Qwen4` (`5e237873a4201d13484e282cd5aff0d0af4ea354`) & `akiba-tokyo-jp/PS5-Qwen-Flash-Next` (`33121b844490304ec308f8e9d62b0cdb009335ec`) |
| Driver pin | `akiba-tokyo-jp/PS5-Vulkan-Inference` (`9c4bcc0e56b4473007485488831e12e3cc5ac7d3`, `cumulative-compute-gl2-cache-fastwait`, 673 lossless RADV driver tables audited, `f5f3af5d64acb451f3eafafa42ae934eb93975bb4d7e75fb33bac4c2c6c83f01`) |
| Signed SELF (`profile_b_resident`) | `eboot-glimmer15_iq_hybrid_q8kv_swa2048_ub512_wave64.bin` (`18,644,282 B`, `sha256: a0ce2540135c0c18219f7e83f398a4385f3f01b8db659955e770e541bc0bb370`, `self_inspect_ok = true`, 38 base + 14 custom 4-Wave64 fused shaders) |
| Resident GPU trunk (5 banks) | `730` tensors = **`8,540,197,120 B` (`7.9537 GiB`)** across 5 Direct-RAM suballocation banks (`2,077,405,184 B`, `2,076,951,552 B`, `2,045,376,512 B`, `1,825,645,568 B`, `514,818,304 B`; every bank `<= 1.987 GiB` < `2.00 GiB`) |
| SSD `token_embd.weight` | `1` tensor (`Q8_0`, `[6656, 202048]`, `7,072 B/row`) = **`1,428,883,456 B` (`1.3308 GiB`)**, `"MGEMQ801"`, backed by `28.2 MiB` Flexible-RAM `ImmutableRowCache` (`93.77%` measured live hit rate across full qualification) |
| 3:1 ISWA `Q8_0` KV cache | `39` SWA layers (`W = 2048`, `2,560` ring slots = `54,312,960 B` fixed) + `13` Global layers (`7,072 B/tok`) = **`517,783,552 B` (`493.80 MiB`) at `64K`** (`272.80 MiB` at `32K`) |
| Live PS5 memory headroom (`64K` active) | **`1,104.12 MiB` free Direct RAM (`1,120.12 MiB` effective with reclaimable prefix slots >= `1,024 MiB` floor, `+78.68 MiB` wider margin via `ffn_gate+up+SwiGLU` tensor elision)** and **`395.00 MiB` free Flexible RAM** (`>= 264 MiB` floor) |

## Measured PlayStation 5 throughput (`n_ctx = 65,536` (`64K`), `n_ubatch = 256`, `temperature = 0.0`)

| Benchmark suite | Prompt / output tokens | Measured throughput | Highlights |
| --- | :---: | :---: | --- |
| Cold prompt prefill (`PF512`, `n_ubatch = 256`) | `1,388` prompt / `67` gen | **`150.56 tok/s` prefill** | `9,219.2 ms` prefill (`+23.6%`), `23.88 tok/s` decode, exact needle (`1323`) |
| Cold prompt prefill (`PF2K`, `n_ubatch = 256`) | `4,998` prompt / `97` gen | **`152.45 tok/s` prefill** | `32,783.5 ms` prefill (`+25.4%`), `23.67 tok/s` decode, exact needle (`2309`) |
| Cold prompt prefill (`PF4K`, `n_ubatch = 256`) | `10,183` prompt / `95` gen | **`145.22 tok/s` prefill** | `70,122.2 ms` prefill (`+24.5%`, `-17.2 s`), `26.89 tok/s` decode, exact needle (`3737`) |
| Japanese SSE streaming Turn 1 | `278` prompt / `320` gen | **`21.47 tok/s` decode** | `2,375.3 ms` client TTFT, clean ATEM SSE recipient stripping |
| Japanese SSE multi-turn Turn 2 (Direct-RAM prefix hit) | `318` prompt (`256` reused) / `130` gen | **`22.39 tok/s` decode** | **`682.54 ms` client TTFT (`4.23x` faster)**, `52.19 ms` Direct-RAM KV slot restore |
| English technical analysis sustained decode | `243` prompt / `640` gen | **`21.26 tok/s` decode** | `2,063.4 ms` prefill, `0 B/token` runtime SSD trunk reads |
| Native ATEM `to=self` reasoning (`enable_thinking: true`) | `226` prompt / `896` gen | **`22.50 tok/s` decode** | Dedicated `reasoning_content` channel separation |
| Width-5 Session Suffix Automaton JSON patch | `539` prompt / `360` gen | **`41.35 tok/s` decode** | **`+22.3%` over baseline** (`97.67%` acceptance: `252 / 258` accepted across `62` Width-5 steps) |
| ATEM + GBNF agent tool call (Turn 1 SSE, `required`) | `615` prompt / `70` gen | **`25.71 tok/s` decode** | **`+25.0%` over baseline**, GBNF + Width-5 Suffix Automaton, structured `tool_calls` emitted |
| ATEM + GBNF agent tool synthesis (Turn 2, `auto`) | `781` prompt / `101` gen | **`20.98 tok/s` decode** | Cross-turn session suffix retention, clean Japanese telemetry synthesis |

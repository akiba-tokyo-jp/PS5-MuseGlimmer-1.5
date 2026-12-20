# Project status

Status date: **2026-12-20**. Both **offline host verification (`32 / 32` tests across 8 suites, `PS5_operations = 0`)** and **live PlayStation 5 hardware qualification of the Phase 1+2+3-B fused runtime + 2-layer `64K` Live GPU KV Continuation & Flexible/SSD Shared-Prefix Cache (`Title PPSA99195`, `:8088`, `n_ctx = 65,536`, `n_ubatch = 256`, `profile_b_resident`)** — including sub-second multi-turn & brand-new-session **OpenCode** Desktop/CLI coding-agent TTFT — are **complete**.

Committed console execution and deployment flags in [`config/development.json`](../config/development.json) remain disabled (`false`), and zero CI / GitHub Actions workflows exist. The sanitized, IP-free/path-free live console benchmark receipt is recorded in [`docs/qualification-profile-b-resident.json`](qualification-profile-b-resident.json).

## Qualified PS5 configuration & artifacts

| Area | Qualified build / live hardware contract |
| --- | --- |
| Target title / isolation | Dedicated PS5 Home Screen title **`PPSA99195`** (`PS5 Muse Glimmer 1.5 (30B)`), port **`8088`**, runtime `/app0/glimmer15-runtime`, default **`context_tokens = 65,536` (`64K`)**, completely isolated from `PPSA99194` (`:8087`) and `PPSA99191` (`:8086`) |
| Model & imatrix pins | `meta-models/Muse-Glimmer-1.5-30B` (`4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`, Apache-2.0) + `unsloth/Muse-Glimmer-1.5-30B-GGUF` (`ed6648bec6218743a833b54606b4ab8a6fce0d87`, `imatrix_unsloth.gguf_file`, `13,422,912 B`, `sha256: 154313c14878098a17c43e6a2b014847cb95671c6fe892865c07a0944ca92138`) |
| Packed Profile B splits | 4 GGUF v3 splits totaling **`9,982,204,992 B` (`9.2967 GiB`)** (`731` tensors: `730` GDDR6 Direct-RAM resident trunk tensors = `8,540,197,120 B` + `1` NVMe `Q8_0` `token_embd.weight` = `1,428,883,456 B`) |
| Runtime lineage | `akiba-tokyo-jp/PS5-Qwen4` (`5e237873a4201d13484e282cd5aff0d0af4ea354`) & `akiba-tokyo-jp/PS5-Qwen-Flash-Next` (`33121b844490304ec308f8e9d62b0cdb009335ec`) |
| Driver pin | `akiba-tokyo-jp/PS5-Vulkan-Inference` (`9c4bcc0e56b4473007485488831e12e3cc5ac7d3`, `cumulative-compute-gl2-cache-fastwait`, 673 lossless RADV driver tables audited, `f5f3af5d64acb451f3eafafa42ae934eb93975bb4d7e75fb33bac4c2c6c83f01`) |
| Signed SELF (`profile_b_resident`) | `eboot-glimmer15_iq_hybrid_q8kv_swa2048_ub512_wave64.bin` (`18,659,962 B`, `sha256: ce42e6cbd2a5136b1271081ee386e385bb9d66e6e7e7301d45eb8f6a25a15888`, `self_inspect_ok = true`, 38 base + 14 custom 4-Wave64 fused shaders) |
| Resident GPU trunk (5 banks) | `730` tensors = **`8,540,197,120 B` (`7.9537 GiB`)** across 5 Direct-RAM suballocation banks (`2,077,405,184 B`, `2,076,951,552 B`, `2,045,376,512 B`, `1,825,645,568 B`, `514,818,304 B`; every bank `<= 1.987 GiB` < `2.00 GiB`) |
| SSD `token_embd.weight` | `1` tensor (`Q8_0`, `[6656, 202048]`, `7,072 B/row`) = **`1,428,883,456 B` (`1.3308 GiB`)**, `"MGEMQ801"`, backed by `28.2 MiB` Flexible-RAM `ImmutableRowCache` (`93.50%` measured live hit rate across full qualification) |
| 3:1 ISWA `Q8_0` KV cache | `39` SWA layers (`W = 2048`, `2,560` ring slots = `54,312,960 B` fixed) + `13` Global layers (`7,072 B/tok`) = **`517,783,552 B` (`493.80 MiB`) at `64K`** (`272.80 MiB` at `32K`) |
| Live PS5 memory headroom (`64K` active) | **`1,076.12 MiB` free Direct RAM (`1,112.12 MiB` effective with `36.0 MiB` reclaimable prefix slots >= `1,024 MiB` floor; `1,078.12 MiB` effective under `8.4K`-token OpenCode serving)** and **`395.00 MiB` free Flexible RAM (`299.00 MiB` free while holding an active `96.0 MiB` / `7,968`-token OpenCode shared prefix >= `264 MiB` floor)** |

## Measured PlayStation 5 throughput (`n_ctx = 65,536` (`64K`), `n_ubatch = 256`, `temperature = 0.0`)

| Benchmark suite | Prompt / output tokens | Measured throughput | Highlights |
| --- | :---: | :---: | --- |
| Cold prompt prefill (`PF512`, `n_ubatch = 256`) | `1,388` prompt / `67` gen | **`152.68 tok/s` prefill** | `9,091.1 ms` prefill (`+25.3%`), `23.95 tok/s` decode, exact needle (`1323`) |
| Cold prompt prefill (`PF2K`, `n_ubatch = 256`) | `4,998` prompt / `55` gen | **`152.96 tok/s` prefill** | `32,675.2 ms` prefill (`+25.8%`), `25.16 tok/s` decode, exact needle (`2309`) |
| Cold prompt prefill (`PF4K`, `n_ubatch = 256`) | `10,183` prompt / `97` gen | **`145.75 tok/s` prefill** | `69,867.2 ms` prefill (`+25.0%`), `22.80 tok/s` decode, exact needle (`3737`) |
| Japanese SSE streaming Turn 1 | `278` prompt / `320` gen | **`25.70 tok/s` decode** | `2,288.8 ms` client TTFT, clean ATEM SSE recipient stripping |
| Japanese SSE multi-turn Turn 2 (live GPU KV hit) | `563` prompt (`276` reused) / `192` gen | **`23.55 tok/s` decode** | `0.25 ms` in-place live GPU KV trim (`hit_kind = 3`), zero state copy |
| English technical analysis sustained decode | `243` prompt / `640` gen | **`21.25 tok/s` decode** | `2,056.7 ms` prefill, `0 B/token` runtime SSD trunk reads |
| Native ATEM `to=self` reasoning (`enable_thinking: true`) | `226` prompt / `896` gen | **`22.27 tok/s` decode** | Dedicated `reasoning_content` channel separation |
| Width-5 Session Suffix Automaton JSON patch | `539` prompt / `360` gen | **`41.75 tok/s` decode** | **`+23.5%` over baseline** (`97.69%` acceptance: `254 / 260` accepted across `63` Width-5 steps) |
| ATEM + GBNF agent tool call (Turn 1 SSE, `required`) | `615` prompt / `70` gen | **`25.74 tok/s` decode** | **`+25.1%` over baseline**, GBNF + Width-5 Suffix Automaton, structured `tool_calls` emitted |
| ATEM + GBNF agent tool synthesis (Turn 2, `auto`) | `781` prompt (`684` reused) / `100` gen | **`20.98 tok/s` decode** | **`886.4 ms` TTFT (`6.20x` faster vs `5,504.4 ms`)**, `684 / 781` tok reused in `0.12 ms` |
| OpenCode `8.4K`-token multi-turn (`--continue`) | `8,426` prompt (`8,388` reused) / `139` gen | **`741.6 ms` TTFT** | **`78.3x` faster TTFT** (`0.004 ms` in-place GPU KV trim, `639.6 ms` prefill vs `58.0 s`) |
| OpenCode `8.0K`-token brand-new session Turn 1 | `8,030` prompt (`7,968` reused) / `153` gen | **`813.5 ms` TTFT** | **`68.3x` faster Turn-1 TTFT** (`60.6 ms` Flexible-RAM/`"MGPXSSD1"` shared `system+tools` restore vs `55.6 s`) |

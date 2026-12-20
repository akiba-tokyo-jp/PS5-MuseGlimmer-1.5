# Project status

Status date: **2026-12-20**. Both **offline host verification (`27 / 27` tests across 7 suites, `PS5_operations = 0`)** and **live PlayStation 5 hardware qualification at `65,536` (`64K`) context (`Title PPSA99195`, `:8088`, `n_ctx = 65,536`, `n_ubatch = 256`, `profile_b_resident`)** — including end-to-end **OpenCode** Desktop/CLI coding-agent tool execution — are **complete**.

Committed console execution and deployment flags in [`config/development.json`](../config/development.json) remain disabled (`false`), and zero CI / GitHub Actions workflows exist. The sanitized, IP-free/path-free live console benchmark receipt is recorded in [`docs/qualification-profile-b-resident.json`](qualification-profile-b-resident.json).

## Qualified PS5 configuration & artifacts

| Area | Qualified build / live hardware contract |
| --- | --- |
| Target title / isolation | Dedicated PS5 Home Screen title **`PPSA99195`** (`PS5 Muse Glimmer 1.5 (30B)`), port **`8088`**, runtime `/app0/glimmer15-runtime`, default **`context_tokens = 65,536` (`64K`)**, completely isolated from `PPSA99194` (`:8087`) and `PPSA99191` (`:8086`) |
| Model & imatrix pins | `meta-models/Muse-Glimmer-1.5-30B` (`4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`, Apache-2.0) + `unsloth/Muse-Glimmer-1.5-30B-GGUF` (`ed6648bec6218743a833b54606b4ab8a6fce0d87`, `imatrix_unsloth.gguf_file`, `13,422,912 B`, `sha256: 154313c14878098a17c43e6a2b014847cb95671c6fe892865c07a0944ca92138`) |
| Packed Profile B splits | 4 GGUF v3 splits totaling **`9,982,204,992 B` (`9.2967 GiB`)** (`731` tensors: `730` GDDR6 Direct-RAM resident trunk tensors = `8,540,197,120 B` + `1` NVMe `Q8_0` `token_embd.weight` = `1,428,883,456 B`) |
| Runtime lineage | `akiba-tokyo-jp/PS5-Qwen4` (`5e237873a4201d13484e282cd5aff0d0af4ea354`) & `akiba-tokyo-jp/PS5-Qwen-Flash-Next` (`33121b844490304ec308f8e9d62b0cdb009335ec`) |
| Driver pin | `akiba-tokyo-jp/PS5-Vulkan-Inference` (`9c4bcc0e56b4473007485488831e12e3cc5ac7d3`, `cumulative-compute-gl2-cache-fastwait`, 673 lossless RADV driver tables audited, `f5f3af5d64acb451f3eafafa42ae934eb93975bb4d7e75fb33bac4c2c6c83f01`) |
| Signed SELF (`profile_b_resident`) | `eboot-glimmer15_iq_hybrid_q8kv_swa2048_ub512_wave64.bin` (`18,326,810 B`, `sha256: a6046078d5a1559e3b9d8d32d99b2eca25de63aa0705506de6d335dbad80335c`, `self_inspect_ok = true`) |
| Resident GPU trunk (5 banks) | `730` tensors = **`8,540,197,120 B` (`7.9537 GiB`)** across 5 Direct-RAM suballocation banks (`2,077,405,184 B`, `2,076,951,552 B`, `2,045,376,512 B`, `1,825,645,568 B`, `514,818,304 B`; every bank `<= 1.987 GiB` < `2.00 GiB`) |
| SSD `token_embd.weight` | `1` tensor (`Q8_0`, `[6656, 202048]`, `7,072 B/row`) = **`1,428,883,456 B` (`1.3308 GiB`)**, `"MGEMQ801"`, backed by `28.2 MiB` Flexible-RAM `ImmutableRowCache` (`91.51% – 96.69%` measured live hit rate) |
| 3:1 ISWA `Q8_0` KV cache | `39` SWA layers (`W = 2048`, `2,560` ring slots = `54,312,960 B` fixed) + `13` Global layers (`7,072 B/tok`) = **`517,783,552 B` (`493.80 MiB`) at `64K`** (`272.80 MiB` at `32K`) |
| Live PS5 memory headroom (`64K` active) | **`1,165.94 MiB` free Direct RAM at boot (`1,041.44 MiB` effective with reclaimable prefix slots >= `1,024 MiB` floor)** and **`395.00 – 423.00 MiB` free Flexible RAM** (`>= 264 MiB` floor) |

## Measured PlayStation 5 throughput (`n_ctx = 65,536` (`64K`), `n_ubatch = 256`, `temperature = 0.0`)

| Benchmark suite | Prompt / output tokens | Measured throughput | Highlights |
| --- | :---: | :---: | --- |
| Cold prompt prefill (`PF512`, `n_ubatch = 256`) | `1,388` prompt / `67` gen | **`121.78 tok/s` prefill** | `11,398.1 ms` prefill, exact needle retrieval (`1323`) |
| Cold prompt prefill (`PF2K`, `n_ubatch = 256`) | `4,998` prompt / `100` gen | **`121.54 tok/s` prefill** | `41,120.9 ms` prefill, exact needle retrieval (`2309`) |
| Cold prompt prefill (`PF4K`, `n_ubatch = 256`) | `10,183` prompt / `100` gen | **`116.62 tok/s` prefill** | `87,316.1 ms` prefill, exact needle retrieval (`3737`) |
| Japanese SSE streaming Turn 1 | `278` prompt / `320` gen | **`23.60 tok/s` decode** | Clean ATEM SSE recipient stripping |
| Japanese SSE multi-turn Turn 2 (Direct-RAM prefix hit) | `562` prompt (`256` reused) / `156` gen | **`21.53 tok/s` decode** | Direct-RAM KV slot restore, clean 2-sentence summary |
| English technical analysis sustained decode | `243` prompt / `640` gen | **`20.73 – 22.97 tok/s` decode** | `0 B/token` runtime SSD trunk reads |
| Native ATEM `to=self` reasoning (`enable_thinking: true`) | `226` prompt / `896` gen | **`21.80 tok/s` decode** | Dedicated `reasoning_content` channel separation |
| Width-4 PLD JSON configuration patch | `539` prompt / `360` gen | **`33.81 – 38.32 tok/s` decode** | **`97.07%` acceptance** (`232 / 239` accepted, `76` Width-4 steps) |
| ATEM + GBNF agent tool call (Turn 1 SSE, `required`) | `615` prompt / `70` gen | **`20.56 tok/s` decode** | Exact Top-64 GBNF shortlist, structured `tool_calls` emitted |
| ATEM + GBNF agent tool synthesis (Turn 2, `auto`) | `781` prompt (`576` reused) / `101` gen | **`20.35 tok/s` decode** | `53.26 ms` KV restore (`3.39x` faster prefill), Japanese synthesis |

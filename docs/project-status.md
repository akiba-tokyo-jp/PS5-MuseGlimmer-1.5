# Project status

Status date: **2026-12-21**. Both **offline host verification (`36 / 36` tests across 8 suites, `PS5_operations = 0`)** and **live PlayStation 5 hardware qualification of cumulative Stage A (3-way `pnp` Post/Residual/Pre-RMSNorm, 1-Wave64 `qknorm_rope`, `HAS_GATE` `wog`, single-syscall fence coalescing) + Stage B (`0.598s` / `14.28 GiB/s` in-place `SOA4` GDDR6 weight transposer + `SOA4` decode shaders + `128x128x32` `l_warptile_mmq` `SOA4` prefill GEMM) + Stage C (asymmetric `K = Q8_0, V = Q4_0` 64K ISWA KV cache freeing `+116.19 MiB` KV Direct RAM & `+405.82 MiB` total Direct-RAM headroom) (`Title PPSA99195`, `:8088`, `n_ctx = 65,536`, `n_ubatch = 256`, `profile_b_resident`)** — including end-to-end 4-stage **OpenCode** CLI multi-turn, fresh-session shared-prefix, and `read` tool-execution verification — are **complete**.

Committed console execution and deployment flags in [`config/development.json`](../config/development.json) remain disabled (`false`), and zero CI / GitHub Actions workflows exist. The sanitized, IP-free/path-free live console benchmark receipt is recorded in [`docs/qualification-profile-b-resident.json`](qualification-profile-b-resident.json).

## Qualified PS5 configuration & artifacts

| Area | Qualified build / live hardware contract |
| --- | --- |
| Target title / isolation | Dedicated PS5 Home Screen title **`PPSA99195`** (`PS5 Muse Glimmer 1.5 (30B)`), port **`8088`**, runtime `/app0/glimmer15-runtime`, default **`context_tokens = 65,536` (`64K`)**, completely isolated from `PPSA99194` (`:8087`) and `PPSA99191` (`:8086`) |
| Model & imatrix pins | `meta-models/Muse-Glimmer-1.5-30B` (`4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`, Apache-2.0) + `unsloth/Muse-Glimmer-1.5-30B-GGUF` (`ed6648bec6218743a833b54606b4ab8a6fce0d87`, `imatrix_unsloth.gguf_file`, `13,422,912 B`, `sha256: 154313c14878098a17c43e6a2b014847cb95671c6fe892865c07a0944ca92138`) |
| Packed Profile B splits | 4 GGUF v3 splits totaling **`9,982,204,992 B` (`9.2967 GiB`)** (`731` tensors: `730` GDDR6 Direct-RAM resident trunk tensors = `8,540,197,120 B` + `1` NVMe `Q8_0` `token_embd.weight` = `1,428,883,456 B`) |
| Runtime lineage | `akiba-tokyo-jp/PS5-Qwen4` (`5e237873a4201d13484e282cd5aff0d0af4ea354`) & `akiba-tokyo-jp/PS5-Qwen-Flash-Next` (`33121b844490304ec308f8e9d62b0cdb009335ec`) |
| Driver pin | `akiba-tokyo-jp/PS5-Vulkan-Inference` (`9c4bcc0e56b4473007485488831e12e3cc5ac7d3`, `cumulative-compute-gl2-cache-fastwait`, 673 lossless RADV driver tables audited, `f5f3af5d64acb451f3eafafa42ae934eb93975bb4d7e75fb33bac4c2c6c83f01`) |
| Signed SELF (`profile_b_resident`) | `eboot-glimmer15_iq_hybrid_q8kv_swa2048_ub512_wave64.bin` (`18,978,330 B`, `sha256: 20af98144743c1c236aafed8b531e1e87b39618a70b3afa56bbec9577fd6d9b8`, `self_inspect_ok = true`, 38 base + 26 custom Glimmer fused/GEMM shaders `5.1–30.9 KiB <= 32 KiB` SQC I-cache) |
| Resident GPU trunk (5 banks + `SOA4`) | `730` tensors = **`8,540,197,120 B` (`7.9537 GiB`)** across 5 Direct-RAM banks (`<= 1.987 GiB` each); `417` quantized matrices (`8,534,579,456 B`) transposed in-place into 16B-aligned `SOA4` Wave64 tiles in **`597.9 ms` (`14.28 GiB/s`, `0 B` extra VRAM)** |
| SSD `token_embd.weight` | `1` tensor (`Q8_0`, `[6656, 202048]`, `7,072 B/row`) = **`1,428,883,456 B` (`1.3308 GiB`)**, `"MGEMQ801"`, backed by `28.2 MiB` Flexible-RAM `ImmutableRowCache` (`93.26%` measured live hit rate) |
| 3:1 ISWA `K=Q8_0, V=Q4_0` KV cache | `39` SWA layers (`W = 2048`, `2,560` ring slots = `41,533,440 B` fixed) + `13` Global layers (`5,408 B/tok`) = **`395,952,128 B` (`377.61 MiB`) at `64K`** (`-116.19 MiB` vs symmetric `Q8_0` `493.80 MiB`; `208.61 MiB` at `32K`) |
| Live PS5 memory headroom (`64K` active) | **`1,491.94 MiB` raw free Direct RAM (`1,517.94 MiB` effective `>= 1,024 MiB` floor; `1,385.94 MiB` raw free / `1,507.94 MiB` effective while holding a `7,968`-token OpenCode shared `system+tools` prefix directly in Direct RAM)** and **`394.00 MiB` free Flexible RAM (`>= 264 MiB` floor)** |

## Measured PlayStation 5 throughput (`n_ctx = 65,536` (`64K`), `n_ubatch = 256`, `kv_type = q8_0_q4_0`, `temperature = 0.0`)

| Benchmark suite | Prompt / output tokens | Measured throughput | Highlights |
| --- | :---: | :---: | --- |
| Cold prompt prefill (`PF512`, `n_ubatch = 256`) | `1,388` prompt / `99` gen | **`144.44` (cold cache) / `165.80 tok/s` (warm)** | `128x128x32` `l_warptile_mmq` `SOA4` GEMM, `27.15 tok/s` decode, exact needle (`1323`) |
| Cold prompt prefill (`PF2K`, `n_ubatch = 256`) | `4,998` prompt / `92` gen | **`157.26 tok/s` prefill** | `31,781.4 ms` prefill (`+2.8%` over `152.91`), `25.36 tok/s` decode, exact needle (`2309`) |
| Cold prompt prefill (`PF4K`, `n_ubatch = 256`) | `10,183` prompt / `95` gen | **`148.31 tok/s` prefill** | `68,659.9 ms` prefill (`+1.7%` over `145.76`), `31.30 tok/s` decode, exact needle (`3737`) |
| Japanese SSE streaming Turn 1 | `278` prompt / `320` gen | **`28.65 tok/s` decode** | **`+9.6%` over `26.15` baseline**, `3.17 ms` 1-pass tokenize, clean ATEM SSE recipient stripping |
| Japanese SSE multi-turn Turn 2 (live GPU KV hit) | `459` prompt (`276` reused) / `169` gen | **`27.19 tok/s` decode** | **`+13.1%` over `24.05` baseline**, `0.25 ms` in-place live GPU KV trim (`hit_kind = 3`) |
| English technical analysis sustained decode | `243` prompt / `640` gen | **`23.61 – 24.76 tok/s` decode** | **`+10.7%`–`+16.1%` over `21.33` baseline**, `0 B/token` runtime SSD trunk reads |
| Native ATEM `to=self` reasoning (`enable_thinking: true`) | `226` prompt / `896` gen | **`25.61 tok/s` decode** | **`+13.6%` over `22.55` baseline**, dedicated `reasoning_content` channel separation |
| Width-5 / `Tree-5` Suffix Automaton JSON patch | `539` prompt / `360` gen | **`47.81 – 48.66 tok/s` decode** | **`+41.5%`–`+44.0%` over unspeculated baseline** (`96.96%` acceptance: `255 / 263`) |
| ATEM + GBNF agent tool call (Turn 1 SSE, `required`) | `615` prompt / `70` gen | **`29.17 tok/s` decode** | **`+8.9%` over `26.78` (`+41.7%` over initial baseline)**, GBNF + `Tree-5` Suffix Automaton |
| ATEM + GBNF agent tool synthesis (Turn 2, `auto`) | `781` prompt (`684` reused) / `100` gen | **`23.88 tok/s` decode** | **`+11.7%` over `21.38`**, `684 / 781` in-place GPU KV + `<|eot|>` BPE reused (`2.43 ms` tokenize) |
| OpenCode `8.3K`-token `read` tool loop (`config/app.json`) | `8,307` prompt (`8,032` reused) / `51` gen | **`23.80 tok/s` decode** | `0.16 ms` in-place GPU KV trim (`hit_kind = 3`), `78.4%` `Tree-5` acceptance, `1,507.94 MiB` Direct headroom |
| OpenCode `8.0K`-token brand-new session (`--archived`) | `8,041` prompt (`7,968` reused) / `345` gen | **`23.95 tok/s` decode** | `47.46 ms` Direct-RAM shared-prefix restore + `0.72 ms` `<|eot|>` BPE cache (`1,373.8 ms` TTFT vs `55.6 s`) |

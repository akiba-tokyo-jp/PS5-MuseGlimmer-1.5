# Project status

Status date: **2026-12-20**. Host implementation, 731-tensor / 5-bank memory pricing,
10 new/specialized RDNA 2 `gfx1013` Wave64 SPIR-V compute shaders (`38` custom
Wave64 shaders total), native ATEM + GBNF Tool-Calling OpenAI HTTP/SSE server,
signed Prospero `eboot.bin` SELF cross-compilation, and all 7 offline host
verification suites are **complete and verified offline (`PS5_operations = 0`)**.

Live PlayStation 5 console qualification and on-hardware throughput measurement
remain **pending** (committed flags in [`config/development.json`](../config/development.json)
remain `false`). No host check or theoretical memory-bandwidth estimate is
reported as a measured console result.

## Host-verified PS5 target configuration

| Area | Verified host build / contract |
| --- | --- |
| Target title / isolation | Dedicated PS5 Title `PPSA99195` (`PS5 Muse Glimmer 1.5 (30B)`), port `8088`, runtime `/app0/glimmer15-runtime`, completely isolated from `PPSA99194` (`:8087`) and `PPSA99191` (`:8086`) |
| Model & imatrix pins | `meta-models/Muse-Glimmer-1.5-30B` (`4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`, Apache-2.0) + `unsloth/Muse-Glimmer-1.5-30B-GGUF` (`ed6648bec6218743a833b54606b4ab8a6fce0d87`, `imatrix_unsloth.gguf_file`, `13,422,912 B`) |
| Runtime lineage | `akiba-tokyo-jp/PS5-Qwen4` (`5e237873a4201d13484e282cd5aff0d0af4ea354`) & `akiba-tokyo-jp/PS5-Qwen-Flash-Next` (`33121b844490304ec308f8e9d62b0cdb009335ec`) |
| Driver pin | `akiba-tokyo-jp/PS5-Vulkan-Inference` (`9c4bcc0e56b4473007485488831e12e3cc5ac7d3`, `cumulative-compute-gl2-cache-fastwait`, 673 lossless RADV driver tables audited, `f5f3af5d64acb451f3eafafa42ae934eb93975bb4d7e75fb33bac4c2c6c83f01`) |
| Signed SELF (`profile_b_resident`) | `eboot-glimmer15_iq_hybrid_q8kv_swa2048_ub512_wave64.bin` (`18,420,218 B`, `sha256: 6512ddafbe68bf996751b45e71b7bcc79554367d5b04aefd7d90e108a4fc9f76`, `self_inspect_ok = true`, `PS5_operations = 0`) |
| Resident GPU trunk (5 banks) | `730` tensors = **`8,540,197,120 B` (`7.9537 GiB`)** across 5 Direct-RAM suballocation banks (`2,077,405,184 B`, `2,076,951,552 B`, `2,045,376,512 B`, `1,825,645,568 B`, `514,818,304 B`; every bank `<= 1.987 GiB` < `2.00 GiB`) |
| SSD `token_embd.weight` | `1` tensor (`Q8_0`, `[6656, 202048]`, `7,072 B/row`) = **`1,428,883,456 B` (`1.3308 GiB`)**, `"MGEMQ801"`, backed by `28.2 MiB` Flexible-RAM `ImmutableRowCache` (`4,096` cached rows) |
| 3:1 ISWA `Q8_0` KV cache | `39` SWA layers (`W = 2048`, `2,560` ring slots = `54,312,960 B` fixed) + `13` Global layers (`7,072 B/tok`) = **`286,048,256 B` (`272.80 MiB`) at `32K`** / **`517,783,552 B` (`493.80 MiB`) at `64K`** |
| OS reserve floors & policy | Preserves `>= 1,024 MiB` Direct RAM and `>= 264 MiB` Flexible RAM OS floors; all flags in [`config/development.json`](../config/development.json) remain `false`; zero CI workflows |

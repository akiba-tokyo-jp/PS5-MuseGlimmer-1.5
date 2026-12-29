# Project Status

Status date: **2026-12-29**. Both **offline host verification (`51 / 51` tests across 10 suites, `PS5_operations = 0`)** and **live PlayStation 5 hardware qualification (`Title PPSA99195`, `:8088`)** are complete for both supported configurations:

1. **Main Configuration — Dual-PS5 Full 4.25-Bit (`IQ4_XS`, `28L + 24L`, `n_ctx = 1,048,576` `1M` Hierarchical GDDR6 Hot RAM Ring [Head `4,096`-Page / `262,144`-Tok / `728.0 MiB` Direct-RAM Ring = `278,528`-Tok 100% GDDR6 Window w/ `100%` RAM Hit & `0` SSD Reads] + Content-Addressable Persistent NVMe KV Vault [`1.61–1.73 s` Cross-Session & Post-Reboot Long-Doc Restore, `80.0x`] + 128-Subquery Z-Score Quest Top-K Exact-Window GPU Attention & 52-Layer Head->Tail Page Sync + Up-to-`1024`-Tok [`512` GL2-Optimal Default] Fused `PNP -> X_fp16` & `FGU (SwiGLU) -> X_fp16` [`54 MiB` Disjoint GL2 Ring] + Single-Pass Asymmetric-Wave 4-Wave64 `128×128` Pure-FP16 GEMM + Single-Pass Wave64 `GQA-16` Direct-Quantized `Q8_0/Q4_0` Prefill FlashAttention [`4 MiB` GL2 Resident, `-94.9%` KV Traffic] + Cross-Backend PHOTON Bounded Active-KV Slicing + Double-Buffered Tail `1GbE` RX Prefetcher & Non-Blocking Async Vault Checkpoint I/O [`342.5–379.3 tok/s` Cold Prefill, `0.89–0.94 s` Mean Short TTFT] + Symmetric Idle-Window Pass-B & Dual-Root `2×2` / Stochastic / Live-Suffix Head 28L Speculative Pipeline Prefetch + Single-Submit 5-Layer `DFlash-2` `Q4AM`-Preseeded Aged-LFU & Mode-Aware Sequoia `CTree-4/6` + Fast `_c1` Single-Col Default + Two-Tier Lossless Stochastic/GBNF `Q4SK`/`SACK`/`FCOL` Tree Rejection + Verified-Split Fast Boot)**: [`docs/qualification-dual-ps5-iq4xs.json`](qualification-dual-ps5-iq4xs.json)
2. **Standalone Configuration — Single-PS5 2-Bit Hybrid (`profile_b_resident`, `n_ctx = 65,536` `64K`, 1-Layer `GlimmerEagle1L`)**: [`docs/qualification-profile-b-resident.json`](qualification-profile-b-resident.json)

Committed console execution and deployment flags in [`config/development.json`](../config/development.json) remain disabled (`false`), and automated CI / GitHub Actions remain disabled.

---

## Configuration Summary

| Area | Dual-PS5 Full 4.25-Bit (Main) | Single-PS5 2-Bit Hybrid (Standalone) |
| --- | --- | --- |
| **Title / Isolation** | `PPSA99195` (`:8088` HTTP/SSE + `:8089` LAN RPC) | `PPSA99195` (`:8088` HTTP/SSE), isolated from `PPSA99194` / `PPSA99191` |
| **Model & Assistant Pins** | `meta-models/Muse-Glimmer-1.5-30B` (`4bc2b405...`) + `Muse-Glimmer-1.5-30B-assistant` (`DFlash-2`) | `meta-models/Muse-Glimmer-1.5-30B` (`4bc2b405...`) + Unsloth `imatrix` (`ed6648be...`) |
| **Weight Quantization** | **100% `IQ4_XS` (`4.25 bpw`)** across all 52 layers + `output.weight` (`13.12 GiB`) | Asymmetric `IQ4_XS` / `IQ3_XXS` / `IQ2_S` / `IQ2_XS` (`7.95 GiB` GPU trunk) |
| **Context Window & KV** | **`1,048,576` (`1M`)**, 3:1 ISWA `K=Q8_0, V=Q4_0` (`16K` Exact-Window GPU `kv_base` + Head `4,096`-page [`728.0 MiB` = `278.5K`-tok 100% GDDR6] / Tail `256`-page Hot RAM Ring + `32,768`-page/`2M`-tok Content-Addressable Persistent NVMe KV Vault) | **`65,536` (`64K`)**, 3:1 ISWA `K=Q8_0, V=Q4_0` (`377.6 MiB`) |
| **Speculative Drafter** | Official **5-Layer `DFlash-2`** (`1.80 GiB`, Aged-LFU + Sequoia `CTree-4/6`) + **Head 28L Pipeline Prefetch (Dual-Root `2×2` / Stochastic / Live-Suffix, `63.2–68.3%` hit / `89.5%` chain, `0 B` extra VRAM, `41.12–42.42 tok/s` 6-workload mean)** + Suffix Fast-Fire | Distilled **1-Layer `GlimmerEagle1L`** (`132.9 MiB`, `1.1–1.3 ms`) + Suffix `Tree-5` |
| **`token_embd.weight`** | Full `1.33 GiB` Direct-RAM mirror on Head (`0 B` SSD reads) + `886 MiB` Tail mirror | `1.33 GiB` `Q8_0` on NVMe `O_DIRECT` + `28.2 MiB` Flexible-RAM row cache |

---

## Matched Hardware Benchmarks

### 1. Dual-PS5 Full 4.25-Bit (`IQ4_XS` · `1M` Context · 5-Layer `DFlash-2`)

| Benchmark Category | Measured Performance | Conditions & Receipt Details ([`qualification-dual-ps5-iq4xs.json`](qualification-dual-ps5-iq4xs.json)) |
| --- | :---: | --- |
| **1. Startup-to-Ready & Model Load** | **Head `12.97 s` / Tail `14.06 s`** | Warm boot-to-ready w/ verified-split stamps (`-90.9%` vs `142.2 s`; model load Head `8.35 s` / Tail `8.01 s`) |
| **2. Live Free Memory Headroom** | **Head `1,803–3,206 MiB` / Tail `1,239–2,315 MiB`** | Free Direct RAM (`>= 1.80 GiB` Head steady-state WITH `728.0 MiB` `4,096`-page Hot RAM KV Ring mapped; Free Flexible RAM: `419–420 MiB`; floors `>= 1,024 / 264 MiB`) |
| **3. Cold Prompt Prefill** | **`342.5 – 379.3 tok/s`** | `2.5K–9.5K` **`349.7–371.1 tok/s` (`379.34 tok/s` sustained slope)**; **`37.1K` cold + 2-pass Quest + Vault-indexed `342.50 tok/s` (`108.31 s`)**; short-prompt mean TTFT **`0.89–0.94 s`** |
| **4. Japanese Chat & Technical Decode** | **`30.80 – 44.32 tok/s`** | Streaming SSE (`30.80–44.32 tok/s` w/ `1M` + Vault active; **`29.6–43.8 tok/s`** at `temperature = 0.6`) |
| **5. English Chat & Technical Decode** | **`34.71 – 40.29 tok/s`** | Streaming SSE **`34.71–39.42 tok/s`** (**`41.12–42.42 tok/s` 6-workload mean**, **`36.03–38.42 tok/s` 4-chat mean**) |
| **6. C++20 / JSON / GBNF Tool Decode** | **`41.38 – 45.99 tok/s`** (JSON **`58.78–62.30`** / GBNF **`60.08 tok/s`**) | C++20 **`41.38–44.46 tok/s`** (`51.30–53.38 tok/s` 2-code mean); `tool_choice="required"` **`60.08 tok/s`**; `json_schema` **`41.79 tok/s`** (`exact_match=true`) |
| **7. Non-Speculative Baseline (`M = 1`)** | **`25.75 – 26.55 tok/s`** | Pure 4.25-bit GPU decode (`26.50 tok/s` fast `_c1` default; `29.48–32.59 tok/s` Suffix-only) |
| **8. `37K–1M` Persistent NVMe Vault / Recall** | **`100%` Head RAM Hit · `1.61 s` Post-Reboot (`80.0x`)** | **`37.1K` 4-Needle `4/4` recall (Head `116/116` GDDR6 RAM hits [`0` SSD reads]; Cross-Session `1.73 s` prefill / `1.98 s` TTFT @ `58.42 tok/s`; Post-Reboot `1.61 s` prefill / `1.88 s` TTFT @ `51.87–52.73 tok/s`; Turn 2 `2.25 s` / `57.14 tok/s`)**; **`1M` boundary `38.60–40.10 tok/s`** |

### 2. Single-PS5 2-Bit Hybrid (`Profile B` · `64K` Context · 1-Layer `Eagle1L`)

| Benchmark Category | Measured Performance | Conditions & Receipt Details ([`qualification-profile-b-resident.json`](qualification-profile-b-resident.json)) |
| --- | :---: | --- |
| **1. Startup & GDDR6 Model Load** | **`10.30 s`** (`+0.60 s` `SOA4` transpose) | `7.95 GiB` 5-bank GPU trunk + `132.9 MiB` 1-layer `GlimmerEagle1L` |
| **2. Live Free Memory Headroom** | **`1,149 MiB`** | Effective free Direct RAM (`394 MiB` free Flexible RAM; floors `>= 1,024 / 264 MiB`) |
| **3. Cold Prompt Prefill** | **`164.7 – 139.5 tok/s`** | `164.7 tok/s` (`1.4K`) / `152.5 tok/s` (`10.2K`) / `139.5 tok/s` (`21.2K`) |
| **4. Japanese Technical Prose Decode** | **`29.84 tok/s`** (Turn 2 **`27.09 tok/s`**) | Streaming SSE (Turn 1 `320` tokens / Turn 2 continuation) |
| **5. English Technical Analysis Decode** | **`25.07 tok/s`** | Streaming SSE (`640`-token sustained generation: `24.90–25.07 tok/s`) |
| **6. C++ / Reasoning & Structured JSON** | **`27.37 tok/s`** (JSON **`47.79 tok/s`**) | `896`-tok `to=self` reasoning `27.37 tok/s` / JSON patch `47.79 tok/s` (`58.8 tok/s` peak) |
| **7. Non-Speculative Baseline (`M = 1`)** | **`24.31 – 24.38 tok/s`** | Pure 2-bit Hybrid GPU decode (`25.15 tok/s` Suffix-only -> `25.7–29.8 tok/s` w/ Eagle1L) |
| **8. OpenCode Agent Multi-Turn / Switch** | **`0.64 s` TTFT · `29.57 tok/s`** | `21.9K`-tok session continuation (`0.13 ms` Live-KV trim; cold chat `25.0–26.3 tok/s`) |

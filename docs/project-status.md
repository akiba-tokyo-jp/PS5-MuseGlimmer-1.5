# Project Status

Status date: **2026-12-28**. Both **offline host verification (`44 / 44` tests across 9 suites, `PS5_operations = 0`)** and **live PlayStation 5 hardware qualification (`Title PPSA99195`, `:8088`)** are complete for both supported configurations:

1. **Main Configuration — Dual-PS5 Full 4.25-Bit (`IQ4_XS`, `28L + 24L`, `n_ctx = 131,072` `128K`, Single-Submit 5-Layer `DFlash-2` `CTree-4/6` + Lossless Stochastic `Q4SK` Tree Rejection + 16-Slot Head/Tail NVMe SSD & `DFlash-2` KV Sync)**: [`docs/qualification-dual-ps5-iq4xs.json`](qualification-dual-ps5-iq4xs.json)
2. **Standalone Configuration — Single-PS5 2-Bit Hybrid (`profile_b_resident`, `n_ctx = 65,536` `64K`, 1-Layer `GlimmerEagle1L`)**: [`docs/qualification-profile-b-resident.json`](qualification-profile-b-resident.json)

Committed console execution and deployment flags in [`config/development.json`](../config/development.json) remain disabled (`false`), and automated CI / GitHub Actions remain disabled.

---

## Configuration Summary

| Area | Dual-PS5 Full 4.25-Bit (Main) | Single-PS5 2-Bit Hybrid (Standalone) |
| --- | --- | --- |
| **Title / Isolation** | `PPSA99195` (`:8088` HTTP/SSE + `:8089` LAN RPC) | `PPSA99195` (`:8088` HTTP/SSE), isolated from `PPSA99194` / `PPSA99191` |
| **Model & Assistant Pins** | `meta-models/Muse-Glimmer-1.5-30B` (`4bc2b405...`) + `Muse-Glimmer-1.5-30B-assistant` (`DFlash-2`) | `meta-models/Muse-Glimmer-1.5-30B` (`4bc2b405...`) + Unsloth `imatrix` (`ed6648be...`) |
| **Weight Quantization** | **100% `IQ4_XS` (`4.25 bpw`)** across all 52 layers + `output.weight` (`13.12 GiB`) | Asymmetric `IQ4_XS` / `IQ3_XXS` / `IQ2_S` / `IQ2_XS` (`7.95 GiB` GPU trunk) |
| **Context Window & KV** | **`131,072` (`128K`)**, 3:1 ISWA `K=Q8_0, V=Q4_0` | **`65,536` (`64K`)**, 3:1 ISWA `K=Q8_0, V=Q4_0` (`377.6 MiB`) |
| **Speculative Drafter** | Official **5-Layer `DFlash-2`** (`1.80 GiB`, `6.27 ms` fused, `CTree-4/6`, lossless `temperature > 0`) + Suffix Fast-Fire | Distilled **1-Layer `GlimmerEagle1L`** (`132.9 MiB`, `1.1–1.3 ms`) + Suffix `Tree-5` |
| **`token_embd.weight`** | Full `1.33 GiB` Direct-RAM mirror on Head (`0 B` SSD reads) + `886 MiB` Tail mirror | `1.33 GiB` `Q8_0` on NVMe `O_DIRECT` + `28.2 MiB` Flexible-RAM row cache |

---

## Matched Hardware Benchmarks

### 1. Dual-PS5 Full 4.25-Bit (`IQ4_XS` · `128K` Context · 5-Layer `DFlash-2`)

| Benchmark Category | Measured Performance | Conditions & Receipt Details ([`qualification-dual-ps5-iq4xs.json`](qualification-dual-ps5-iq4xs.json)) |
| --- | :---: | --- |
| **1. Startup & GDDR6 Model Load** | **Head `8.36 s` / Tail `8.06 s`** | `6.70 GiB` Head + `6.41 GiB` Tail `IQ4_XS` weights + `1.80 GiB` 5-layer `DFlash-2` |
| **2. Live Free Memory Headroom** | **Head `2,206 MiB` / Tail `1,299 MiB`** | Free Direct RAM after 6-WS switch (Free Flexible RAM: Head `420 MiB` / Tail `392 MiB`; floors `>= 1,024 / 264 MiB`) |
| **3. Cold Prompt Prefill** | **`267 – 272.7 tok/s`** | `2,921`-tok OpenCode prompt (`10.94 s`); short-prompt TTFT `1.04–1.14 s` (`-19.6%`) |
| **4. Japanese Technical Prose Decode** | **`36.95 – 39.47 tok/s`** | Streaming SSE (`256` tokens, `1.33 s` TTFT; **`36.40 tok/s`** at `temperature = 0.6`) |
| **5. English Technical Analysis Decode** | **`38.73 – 40.29 tok/s`** | Streaming SSE `38.73–39.22 tok/s` (`40.29 tok/s` & `1.04 s` TTFT at `reasoning_effort="none"`) |
| **6. C++20 Coding & Structured JSON** | **`41.69 – 43.48 tok/s`** (JSON **`57.83 tok/s`**) | `256–1,536`-tok C++20 `39.51–43.48 tok/s`; `temp = 0.6` 4-workload mean **`39.85–40.00 tok/s`** |
| **7. Non-Speculative Baseline (`M = 1`)** | **`26.55 tok/s`** | Pure 4.25-bit GPU decode (`29.56 tok/s` Suffix-only; `96/96` exact w/ `ps5_strict_determinism`) |
| **8. OpenCode Agent Multi-Turn / Switch** | **`0.68 – 0.84 s` TTFT · `40.6 – 54.6 tok/s`** | Live-KV Turn 2 `0.84 s` (`43.9 tok/s`); 5–6 WS NVMe SSD + `DFlash-2` restore `0.68–0.78 s` |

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

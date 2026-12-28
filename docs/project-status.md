# Project Status

Status date: **2026-12-28**. Both **offline host verification (`44 / 44` tests across 9 suites, `PS5_operations = 0`)** and **live PlayStation 5 hardware qualification (`Title PPSA99195`, `:8088`)** are complete for both supported configurations:

1. **Main Configuration — Dual-PS5 Full 4.25-Bit (`IQ4_XS`, `28L + 24L`, `n_ctx = 131,072` `128K`, Single-Submit 5-Layer `DFlash-2` Dynamic `CTree-6` + `Suffix Fast-Fire` + GPU Wire Packer)**: [`docs/qualification-dual-ps5-iq4xs.json`](qualification-dual-ps5-iq4xs.json)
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
| **Speculative Drafter** | Official **5-Layer `DFlash-2`** (`1.80 GiB`, `~8.0 ms` fused, Dynamic `CTree-6`) + Suffix Fast-Fire | Distilled **1-Layer `GlimmerEagle1L`** (`132.9 MiB`, `1.1–1.3 ms`) + Suffix `Tree-5` |
| **`token_embd.weight`** | Full `1.33 GiB` Direct-RAM mirror on Head (`0 B` SSD reads) + `886 MiB` Tail mirror | `1.33 GiB` `Q8_0` on NVMe `O_DIRECT` + `28.2 MiB` Flexible-RAM row cache |

---

## Matched Hardware Benchmarks

### 1. Dual-PS5 Full 4.25-Bit (`IQ4_XS` · `128K` Context · 5-Layer `DFlash-2`)

| Benchmark Category | Measured Performance | Conditions & Receipt Details ([`qualification-dual-ps5-iq4xs.json`](qualification-dual-ps5-iq4xs.json)) |
| --- | :---: | --- |
| **1. Startup & GDDR6 Model Load** | **Head `8.36 s` / Tail `8.06 s`** | `6.70 GiB` Head + `6.41 GiB` Tail `IQ4_XS` weights + `1.80 GiB` 5-layer `DFlash-2` |
| **2. Live Free Memory Headroom** | **Head `2,185 MiB` / Tail `1,188 MiB`** | Free Direct RAM (Free Flexible RAM: Head `421 MiB` / Tail `392 MiB`; floors `>= 1,024 / 264 MiB`) |
| **3. Cold Prompt Prefill** | **`272.7 tok/s`** | `2,921`-token 20-tool OpenCode initial prompt (`10.71 s`) |
| **4. Japanese Technical Prose Decode** | **`39.05 tok/s`** | Streaming SSE (`39.14 tok/s` client SSE, `256` tokens, `1.48 s` TTFT) |
| **5. English Technical Analysis Decode** | **`34.68 – 37.36 tok/s`** | Long analysis `33.91–34.68 tok/s` (`256` tok) / Architecture summary `37.36 tok/s` (`128` tok) |
| **6. C++20 Coding & Structured JSON** | **`36.30 – 39.69 tok/s`** (JSON **`53.78 tok/s`**) | `256–1,536`-tok C++20 `36.30–39.69 tok/s`; structured JSON config `53.78 tok/s` |
| **7. Non-Speculative Baseline (`M = 1`)** | **`25.71 tok/s`** | Pure 4.25-bit GPU decode (`28.26 tok/s` Suffix-only -> `37.4–41.0 tok/s` w/ DFlash-2) |
| **8. OpenCode Agent Multi-Turn / Switch** | **`0.70 s` TTFT · `41.00 tok/s`** | 5-workspace switch (`2,880`-tok Direct-RAM restore in `32.4 ms`; cold Turn 1 `32.06 tok/s`) |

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

# Project Status

Status date: **2026-12-28**. Both **offline host verification (`46 / 46` tests across 9 suites, `PS5_operations = 0`)** and **live PlayStation 5 hardware qualification (`Title PPSA99195`, `:8088`)** are complete for both supported configurations:

1. **Main Configuration — Dual-PS5 Full 4.25-Bit (`IQ4_XS`, `28L + 24L`, `n_ctx = 131,072` `128K`, Single-Submit 5-Layer `DFlash-2` `Q4AM`-Preseeded Aged-LFU & Mode-Aware Sequoia `CTree-4/6` + Fast `_c1` Single-Col Default + Two-Tier Lossless Stochastic/GBNF `Q4SK`/`SACK`/`FCOL` Tree Rejection + 32-Slot 8-GiB Head/Tail NVMe SSD & `2,048`-Tok `DFlash-2` KV Sync + Verified-Split Fast Boot)**: [`docs/qualification-dual-ps5-iq4xs.json`](qualification-dual-ps5-iq4xs.json)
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
| **Speculative Drafter** | Official **5-Layer `DFlash-2`** (`1.80 GiB`, `6.23 ms` fused, Aged-LFU + Sequoia `CTree-4/6`, lossless `temp > 0` & `60.1 tok/s` GBNF) + Suffix Fast-Fire | Distilled **1-Layer `GlimmerEagle1L`** (`132.9 MiB`, `1.1–1.3 ms`) + Suffix `Tree-5` |
| **`token_embd.weight`** | Full `1.33 GiB` Direct-RAM mirror on Head (`0 B` SSD reads) + `886 MiB` Tail mirror | `1.33 GiB` `Q8_0` on NVMe `O_DIRECT` + `28.2 MiB` Flexible-RAM row cache |

---

## Matched Hardware Benchmarks

### 1. Dual-PS5 Full 4.25-Bit (`IQ4_XS` · `128K` Context · 5-Layer `DFlash-2`)

| Benchmark Category | Measured Performance | Conditions & Receipt Details ([`qualification-dual-ps5-iq4xs.json`](qualification-dual-ps5-iq4xs.json)) |
| --- | :---: | --- |
| **1. Startup-to-Ready & Model Load** | **Head `12.96 s` / Tail `14.21 s`** | Warm boot-to-ready w/ verified-split stamps (`-90.9%` vs `142.2 s`; model load Head `8.38 s` / Tail `7.98 s`) |
| **2. Live Free Memory Headroom** | **Head `2,264–3,660 MiB` / Tail `1,313–2,209 MiB`** | Free Direct RAM (idle to multi-WS cached; Free Flexible RAM: Head `420 MiB` / Tail `332–420 MiB`; floors `>= 1,024 / 264 MiB`) |
| **3. Cold Prompt Prefill** | **`271.3 – 279.5 tok/s`** | `5K–13.1K` cold prompts (`kPrefillFaChunkQ = 128`); short-prompt raw TTFT `1.06–1.16 s`, visible TTFT **`1.04–1.23 s`** (`-66.5%`) |
| **4. Japanese Chat & Technical Decode** | **`35.29 – 40.74 tok/s`** | Streaming SSE (Qual `38.19`, arch `39.30–40.64 tok/s`; **`33.4–43.8 tok/s`** at `temperature = 0.6`) |
| **5. English Chat & Technical Decode** | **`36.49 – 40.29 tok/s`** | Streaming SSE `37.21–39.46 tok/s` (Qual `38.49`; `40.29 tok/s` & `1.04 s` TTFT at `reasoning_effort="none"`) |
| **6. C++20 / JSON / GBNF Tool Decode** | **`39.80 – 45.67 tok/s`** (JSON **`50.1–56.5`** / GBNF **`60.08 tok/s`**) | Turn-2 C++20 **`40.14 tok/s`** (Qual `42.23`); `tool_choice="required"` **`60.08 tok/s`** (`57.06` at `temp=0.4`); `json_schema` **`41.79 tok/s`** (`exact_match=true`) |
| **7. Non-Speculative Baseline (`M = 1`)** | **`25.75 – 26.55 tok/s`** | Pure 4.25-bit GPU decode (`26.50 tok/s` fast `_c1` default; `29.48–32.59 tok/s` Suffix-only) |
| **8. OpenCode Multi-Turn / WS Switch** | **`0.44 – 0.78 s` TTFT · `40.6 – 54.6 tok/s`** | `13.2K` Live-KV Turn 2 **`0.44 s` (`46.68 tok/s`)**; `5.5K` WS return **`0.58 s` (`52.23 tok/s`)**; 32-slot SSD + `2,048`-tok `DFlash-2` restore |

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

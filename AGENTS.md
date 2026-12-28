# Project instructions

Write documentation, diagrams, comments, program messages and new commit/PR
descriptions in English (except `README.md`, which is maintained bilingually in
English and Japanese). Keep conversation in the owner's language. Preserve
technical identifiers and third-party legal notices.

## Current baseline and lineage

Read [current status](docs/project-status.md), [architecture](docs/architecture.md),
and [getting started](docs/getting-started.md) before modifying runtime or build files.

`main` targets dedicated PS5 Title `PPSA99195` (`PS5 Muse Glimmer 1.5 (30B)`,
default port `8088`, model `muse-glimmer-1.5-30b` from
`meta-models/Muse-Glimmer-1.5-30B` `@ 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`,
standalone Profile B `profile_b_resident`), inheriting the native runtime
foundation of [`akiba-tokyo-jp/PS5-Qwen4`](https://github.com/akiba-tokyo-jp/PS5-Qwen4)
(`5e237873a4201d13484e282cd5aff0d0af4ea354`) and
[`akiba-tokyo-jp/PS5-Qwen-Flash-Next`](https://github.com/akiba-tokyo-jp/PS5-Qwen-Flash-Next)
(`33121b844490304ec308f8e9d62b0cdb009335ec`), together with the static RADV
Vulkan driver profile of
[`akiba-tokyo-jp/PS5-Vulkan-Inference`](https://github.com/akiba-tokyo-jp/PS5-Vulkan-Inference)
(`9c4bcc0e56b4473007485488831e12e3cc5ac7d3`, `cumulative-compute-gl2-cache-fastwait`).

Dedicated Title `PPSA99195`, port `8088`, runtime path `/app0/glimmer15-runtime`,
magic headers (`"MGEMQ801"`, `"MGPXSSD1"`), and Blake3 `RADV_PS5_PROFILE_CACHE_ID`
(`ps5-glimmer15-cumulative-compute-gl2-cache-fastwait-d60e61b0912be441`) keep
`PS5-MuseGlimmer-1.5` completely isolated from `PS5-Qwen4` (`PPSA99194`, port `8087`)
and `PS5-Qwen-Flash-Next` (`PPSA99191`, port `8086`).

AMPR/APR/PFS, Kraken, and unbounded file-`mmap` designs remain closed as failed
historical paths inherited from `PS5-Qwen-Flash-Next`. Do not reopen them.

## Native integration invariants

* No reboot/recovery. Use one console IO owner and fresh observations for each
  changed scope.
* Preserve source-worker, lease, FD and GPU completion; ordinary close; original
  identity/deadline/canary checks and reserves (`>= 1,024 MiB` Direct / `>= 264 MiB`
  Flexible OS floors; page floors `1154/7374`). Never force uncertain release.
* Preserve single-buffer (`<= 1.987 GiB` < `2.00 GiB`) Direct-RAM suballocation
  across the 5 resident weight banks and `< 32,768 B` SPIR-V size across all
  custom `ps5_*.comp` RDNA 2 `gfx1013` Wave64 decode shaders.
* Use `PS5-Vulkan-Inference`. Read its instructions and driver integration
  contract before any driver build or relink. Record source/profile/relink
  provenance in [`dependencies.lock.json`](native/glimmer15/dependencies.lock.json).
  Persistent shader/pipeline caches stay off by default and are permitted only
  when isolated under a dedicated Blake3 `RADV_PS5_PROFILE_CACHE_ID`
  (`MESA_DISK_CACHE_DATABASE_EXCLUSIVE=1`).
* Separate hardware constraints from application policies. Price changed
  application resources; never call a policy bound a hardware impossibility.
* Keep committed execution/deployment/validation flags in
  [`config/development.json`](config/development.json) disabled (`false`), and
  keep GitHub Actions / CI disabled (`make ci` and `.github/workflows` are
  prohibited).

## Measurement and continuation

Use `(generated_tokens - 1) * 1000 / decode_ms`, separately for cold, retained,
and exact-prefix regimes. Keep TTFT, prefill, and whole-request latency separate.
Never combine unmatched percentages, relabel host checks or bandwidth projections
as native PS5 measurements, or infer broad quality from short tasks. Disclose
quantization profile, ATEM/GBNF grammar constraints, and full F32/BF16 differences.

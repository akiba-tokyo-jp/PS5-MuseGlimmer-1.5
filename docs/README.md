# Documentation Index

* [`getting-started.md`](getting-started.md) — Offline host verification, checkpoint acquisition, Dual-PS5 Full 4.25-bit (`IQ4_XS`, `128K`) and Single-PS5 2-bit Hybrid (`Profile B`, `64K`) model preparation, PS5 SELF building, runtime staging, and OpenCode client configuration.
* [`architecture.md`](architecture.md) — Technical architecture of the main **Dual-PS5 Full 4.25-Bit (`28L + 24L`, `128K`, 5-Layer `DFlash-2` Dynamic `CTree-5`)** cluster and the standalone **Single-PS5 2-Bit Hybrid (`Profile B`, `64K`, 1-Layer `GlimmerEagle1L`)** runtime.
* [`project-status.md`](project-status.md) — Build provenance, memory headroom, and matched side-by-side hardware benchmarks for Dual-PS5 (4.25-bit) and Single-PS5 (2-bit).
* [`application.md`](application.md) — OpenAI-compatible HTTP/SSE API (`:8088`), ATEM `<atem:function_calls>` & `reasoning_content` separation, lazy GBNF tool constraints, and sampling/loop-escape controls.
* [`qualification-dual-ps5-iq4xs.json`](qualification-dual-ps5-iq4xs.json) — Sanitized live PlayStation 5 hardware benchmark receipt for Dual-PS5 Full 4.25-bit (`IQ4_XS`, `n_ctx = 131,072`).
* [`qualification-profile-b-resident.json`](qualification-profile-b-resident.json) — Sanitized live PlayStation 5 hardware benchmark receipt for Single-PS5 2-bit Hybrid (`Profile B`, `n_ctx = 65,536`).
* [`dependencies-and-licenses.md`](dependencies-and-licenses.md) — Pinned upstream revisions, third-party notices, and distribution boundaries.

# Documentation Index

* [`project-status.md`](project-status.md) — Current build verification status, pinned revisions, signed PS5 `eboot.bin` SELF provenance, live PS5 memory headroom, and measured `tok/s` benchmarks.
* [`qualification-profile-b-resident.json`](qualification-profile-b-resident.json) — Sanitized live PlayStation 5 hardware qualification receipt (`Title PPSA99195`, `:8088`, `n_ctx = 32,768`, `profile_b_resident`).
* [`architecture.md`](architecture.md) — Standalone Profile B (`profile_b_resident`) 5-bank GDDR6 Direct-RAM residency, `Q8_0` `token_embd` `ImmutableRowCache`, 3:1 ISWA `Q8_0` Flash-Attention KV cache, 38 custom `gfx1013` Wave64 SPIR-V shaders, and ATEM + GBNF Tool-Calling Agent pipeline.
* [`getting-started.md`](getting-started.md) — Offline host verification, checkpoint/imatrix acquisition (`tools/glimmer15.py`), Profile B quantization/packing (`tools/convert_glimmer15.py`), PS5 SELF cross-building (`tools/build_glimmer15_openai_server.py`), and `/app0/glimmer15-runtime` staging (`tools/stage_glimmer15_runtime.py`).
* [`application.md`](application.md) — OpenAI-compatible HTTP/SSE endpoints (`:8088`), ATEM `<atem:function_calls>` & `to=self` reasoning translation, GBNF constrained tool calls, and `<|eot|>` prefix caching.
* [`migration-plan.md`](migration-plan.md) — Architectural migration from sparse MoE `PS5-Qwen4` (`PPSA99194`, `:8087`) to dense 52-layer `PS5-MuseGlimmer-1.5` (`PPSA99195`, `:8088`).

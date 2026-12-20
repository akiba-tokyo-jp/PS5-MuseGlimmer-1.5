# Configuration

* [`app.json`](app.json) — Default runtime configuration for isolated PS5 Title `PPSA99195` (`PS5 Muse Glimmer 1.5 (30B)`), listening on port `8088`, model ID `muse-glimmer-1.5-30b`, standalone `profile_b_resident`, `context_tokens = 32768` (`256..65536`), `prefill_tokens = 512`, `kv_type = "q8_0"`, and `O_DIRECT` SSD prefix persistence (`"MGPXSSD1"`).
* [`development.json`](development.json) — Committed console execution and deployment policy gate. All live console/deployment flags remain `false` in Git.
* [`glimmer15_geometry.json`](glimmer15_geometry.json) — Pinned `meta-models/Muse-Glimmer-1.5-30B` (`4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`) and `unsloth/Muse-Glimmer-1.5-30B-GGUF` (`ed6648bec6218743a833b54606b4ab8a6fce0d87`) 52-layer architecture, 731-tensor Profile B quantization byte budget, 5-bank Direct-RAM layout targets, and 3:1 ISWA `Q8_0` KV pricing.

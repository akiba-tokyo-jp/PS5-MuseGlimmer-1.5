# OpenAI & ATEM Tool-Calling API Server (`PPSA99195`, `:8088`)

The PS5 runtime serves an OpenAI-compatible HTTP/SSE API and browser telemetry UI on port **`8088`** (`model = "muse-glimmer-1.5-30b"`):

* `GET /health` & `GET /api/status` — Live readiness, GDDR6 Direct/Flexible memory reserves, `token_embd` RAM mirror / `ImmutableRowCache` hit counters, Wave64 shader dispatch counters, Dual-PS5 RPC & `DFlash-2` / `Eagle1L` speculative metrics, and Prefix KV cache telemetry.
* `GET /v1/models` — Advertises `muse-glimmer-1.5-30b` (`131,072` tokens in Dual-PS5 `128K` mode; `65,536` tokens in Single-PS5 `64K` mode).
* `POST /v1/chat/completions` — Batch JSON and streaming SSE (`stream: true`) chat completions supporting:
  * **OpenAI `tools` & `tool_choice` (`"auto"`, `"none"`, `"required"`, or named function)**: Rendered into Muse Glimmer 1.5's native ATEM schema block and enforced via lazy/deterministic GBNF grammar when invoking tools.
  * **Clean Reasoning Separation (`to=self`)**: Internal `<|start|>assistant to=self<|message|>...<|eom|>` thoughts stream in `reasoning_content` without leaking into `content` or `tool_calls`.
  * **Structured `tool_calls`**: `<atem:function_calls>` blocks are type-coerced against the tool's JSON Schema and emitted as standard OpenAI `tool_calls`.
  * **Sampling & Anti-Loop Protection**: Supports `temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `frequency_penalty`, and `presence_penalty` with exact logit softcapping and automatic intra-turn / cross-turn repetition escape.

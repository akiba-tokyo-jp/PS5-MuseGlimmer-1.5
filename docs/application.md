# OpenAI & ATEM Tool-Calling API Server (`PPSA99195`, `:8088`)

The PS5 runtime serves an OpenAI-compatible HTTP/SSE API and browser telemetry UI on port **`8088`** (`model = "muse-glimmer-1.5-30b"`):

* `GET /health` & `GET /api/status` — Live readiness, Head & Tail `runtime` (`startup_timings`, GDDR6 Direct/Flexible memory reserves, `token_embd` RAM mirror / `ImmutableRowCache` hit counters, Wave64 shader dispatch counters, Dual-PS5 RPC `dtail_wait_steps` / `avg_dtail_wait_us`, `DFlash-2` / `Eagle1L` speculative metrics, and 32-slot Prefix KV cache telemetry).
* `GET /v1/models` — Advertises `muse-glimmer-1.5-30b` (`131,072` tokens in Dual-PS5 `128K` mode; `65,536` tokens in Single-PS5 `64K` mode).
* `POST /v1/chat/completions` — Batch JSON and streaming SSE (`stream: true`) chat completions supporting:
  * **OpenAI `tools` & `tool_choice` (`"auto"`, `"none"`, `"required"`, or named function)**: Rendered into Muse Glimmer 1.5's native ATEM schema block and accelerated at **`57–60 tok/s`** via speculative `DFlash-2` + `Q4SK` / `FCOL` GBNF tree rejection.
  * **Structured Outputs (`response_format`: `{"type": "json_object"}` or `{"type": "json_schema", ...}`)**: Compiled into ATEM-wrapped JSON Schema GBNF grammars (`build_atem_response_format_gbnf_grammar`) with full speculative tree decoding (**`41.8 tok/s`**, bit-exact greedy equivalence) while keeping `to=self` reasoning optional.
  * **Clean Reasoning Separation & Thought-Budget Control (`reasoning_effort` & `enable_thinking`)**: Internal `<|start|>assistant to=self<|message|>...<|eom|>` thoughts stream in `reasoning_content`; supports `"reasoning_effort"` (`"auto"`, `"none"`, `"low"`, `"medium"`, `"high"`) and `"enable_thinking": false` / `chat_template_kwargs.enable_thinking` to skip `to=self` prefill for **`1.04–1.23 s` visible TTFT (`2.98x` faster)**.
  * **Structured `tool_calls`**: `<atem:function_calls>` blocks are type-coerced against the tool's JSON Schema and emitted as standard OpenAI `tool_calls`.
  * **Session & Determinism Controls (`ps5_reset_session`, `ps5_strict_determinism`)**: `ps5_reset_session: true` resets Head/Tail KV cleanly at request start while keeping post-turn Live-KV intact for sub-second Turn-2 follow-ups (`0.44 s` prefill at `13.2K` context); `ps5_strict_determinism` controls unified `_c2` FP16 verification equivalence.
  * **Sampling & Anti-Loop Protection**: Supports `temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `frequency_penalty`, and `presence_penalty` with exact logit softcapping and deterministic intra-turn / cross-turn repetition escape.

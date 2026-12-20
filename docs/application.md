# OpenAI & ATEM Tool-Calling API Server (`PPSA99195`, `:8088`)

The standalone PS5 SELF serves an OpenAI-compatible HTTP/SSE API and browser
telemetry UI on default port **`8088`** (`model = "muse-glimmer-1.5-30b"`):

* `GET /health` — Live Title `PPSA99195` readiness, GDDR6 Direct/Flexible memory reserves, `ImmutableRowCache` (`7,072 B` `Q8_0` rows) hit/miss counters, `38` Wave64 shader dispatch counters, `"MGPXSSD1"` prefix cache stats, and Width-4 PLD acceptance counters.
* `GET /v1/models` — Advertises `muse-glimmer-1.5-30b` (`max_model_len = context_tokens`, default `32768`, configurable `256..65536`).
* `POST /v1/chat/completions` — Non-streaming JSON and streaming SSE (`stream: true`) chat completions with:
  * **OpenAI `tools` & `tool_choice` (`"auto"`, `"none"`, `"required"`, or named function)**: Automatically rendered into Muse Glimmer 1.5's native ATEM schema block (`// Function schemas` + `# Valid recipients`) and constrained via deterministic GBNF grammar (`llama_sampler_init_grammar`) when required.
  * **Reasoning separation (`to=self`)**: Internal `<|start|>assistant to=self<|message|>...<|eom|>` reasoning is emitted cleanly in `reasoning_content` (both batch and streaming SSE deltas) and never leaks into `content` or `tool_calls`.
  * **Structured `tool_calls`**: `<atem:function_calls><atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke></atem:function_calls>` blocks are coerced against the tool's JSON Schema types (`string`, `number`, `integer`, `boolean`, `object`, `array`) and returned as standard OpenAI `tool_calls` with `finish_reason: "tool_calls"`.
  * **Multi-turn `role: "tool"` & `<|eot|>` Prefix Reuse**: Tool outputs are formatted as `<|start|>tool <name><|message|><tool_output name="<name>">...</tool_output><|eot|>` so longest-common-prefix (LCP) KV state and `"MGPXSSD1"` `O_DIRECT` SSD snapshots reuse prior agent turns without re-prefilling history.

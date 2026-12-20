# Contributing

Start with [AGENTS.md](AGENTS.md), [documentation](docs/README.md),
[current status](docs/project-status.md), and [architecture](docs/architecture.md).

## Scope and repository hygiene

Write documentation, comments, program messages, and commit/PR descriptions in
English (`README.md` is maintained bilingually in English and Japanese). Preserve
technical identifiers and third-party legal notices.

Do not include model weights, imatrix files, SDKs, native binaries, credentials,
private captures, console IP addresses, or machine-specific manifests in Git.
GitHub Actions and automated CI workflows are strictly disabled.

## Host checks

Run offline host checks with Python 3.11+ (zero console traffic):

```bash
python3 -B -m unittest -v \
  tests/test_development_policy.py \
  tests/test_driver_inputs.py \
  tests/test_glimmer15_contracts.py \
  tests/test_glimmer15_phase1.py \
  tests/test_glimmer15_phase2_shaders.py \
  tests/test_glimmer15_phase3_atem_and_cache.py \
  tests/test_glimmer15_phase4_self_and_server.py
```

Host compilation, SPIR-V validation, geometry audits, and local stub server
checks do not constitute live PS5 inference or hardware performance evidence.

## Native work and measurement

A source commit does not authorize console deployment. Keep all committed flags
in [`config/development.json`](config/development.json) set to `false`. Preserve
one IO owner, ordinary close, OS memory reserve floors (`>= 1,024 MiB` Direct,
`>= 264 MiB` Flexible), `< 2.00 GiB` per-bank Vulkan allocations, and exact
provenance against `PS5-Vulkan-Inference`, `PS5-Qwen4`, and `PS5-Qwen-Flash-Next`.

Report cold, retained, and exact-prefix decode rates separately via
`(generated_tokens - 1) * 1000 / decode_ms`, separated from TTFT, prefill, and
end-to-end request latency.

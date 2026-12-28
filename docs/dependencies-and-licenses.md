# Dependencies and Licenses

[Project-authored source](../LICENSE) uses the MIT license. That does not relicense models, separately supplied SDKs, driver dependencies, or imported code. Preserve original third-party notices when redistributing source or derivatives.

## Pinned External Inputs

| Input | Source / Terms |
| --- | --- |
| `meta-models/Muse-Glimmer-1.5-30B` & `Muse-Glimmer-1.5-30B-assistant` | [Hugging Face](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B); Apache-2.0 |
| `llama.cpp` / GGML | [Upstream](https://github.com/ggml-org/llama.cpp); MIT |
| `PS5-Vulkan-Inference` | [Upstream](https://github.com/akiba-tokyo-jp/PS5-Vulkan-Inference); component licenses and integration contract |
| PS5 Vulkan / Mesa lineage | [Driver notice](../third_party/notices/native-driver.md) |

[`native/glimmer15/dependencies.lock.json`](../native/glimmer15/dependencies.lock.json) records pinned model, engine, and driver revisions. Model weights are not bundled in this repository.

## Included Notices and References

* [Strata](../third_party/notices/strata/LICENSE): cache, source, and execution design references.
* [Project Maya](../third_party/notices/project-maya/LICENSE): cache-policy references.
* [GGML quantization](../third_party/notices/ggml-quantization/NOTICE.md) and [license](../third_party/notices/ggml-quantization/LICENSE).
* [Native boilerplate](../third_party/notices/native-boilerplate/NOTICE.md) and [license](../third_party/notices/native-boilerplate/LICENSE).
* [SHA-256 helper](../third_party/notices/sha256.md).
* [LZ4](../native/thirdparty/lz4/LICENSE) and [zlib](../native/thirdparty/zlib/README.md).

## Distribution Boundary

This repository distributes research source code, tests, documentation, and small public configuration files. It does not distribute model weights, native executables, proprietary SDK material, or private device captures.

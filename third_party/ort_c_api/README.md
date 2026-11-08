# onnxruntime C API headers (1.28.2)

Headers only, matching the `libonnxruntime.so` that sherpa-onnx ships
(`ORT_API_VERSION` 28 / library 1.28.2).

Do **not** link a second ORT from pip. The trunk embedder
(`CampplusTrunkEmbedder`) finds `libonnxruntime` next to
`libsherpa-onnx-c-api` under `SHERPA_ONNX_ROOT`.

Path is `ort_c_api` (not `onnxruntime*`) so it is not covered by the
distro-bundle gitignore for full ORT trees.

Upstream package:
https://github.com/microsoft/onnxruntime/releases/tag/v1.28.2

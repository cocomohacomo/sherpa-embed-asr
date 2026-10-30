# sherpa-onnx + OpenVINO（Windows）

## 問題

- pip の `sherpa-onnx` は **CPU 専用** `onnxruntime.dll` を同梱（例: 1.28.x）
- `pip install onnxruntime-openvino` は **別ツリー**（例: 1.23/1.24）に EP を入れる
- DLL の差し替えは **ABI / バージョン不一致**で不可（本リポでも禁止）

そのためベンチに `provider=openvino` を渡しても  
`OpenVINOExecutionProvider is not available … Fallback to cpu!` になる。

## 解決（推奨）

Intel の NuGet **`Intel.ML.OnnxRuntime.OpenVino`**（ORT + OV EP + OpenVINO ランタイム）を使い、
sherpa-onnx をその ORT にリンクして再ビルドする。

```powershell
cd D:\DX\asr-sherpa-lfm
# 前提: VS 2022 C++ / CMake / git / Python 3.11
.\scripts\windows\build_sherpa_openvino.ps1
```

成功すると:

| 成果物 | 場所 |
|--------|------|
| ORT+OV ネイティブ | `third_party/onnxruntime-openvino-win-x64/lib` |
| sherpa ソース / build | `third_party/sherpa-onnx` |
| マーカー | `third_party/sherpa_openvino/ready.json` |
| 起動用 env | `third_party/sherpa_openvino/env.bat` |

`ベンチマーク起動.cmd` / harness は `ready.json` があると  
`SHERPA_ONNX_OPENVINO=1` と PATH を自動設定する。

### 確認

```powershell
$env:SHERPA_ONNX_OPENVINO = '1'
python -m asr_sherpa_lfm.harness .\testdata\fixtures\mic_clip_5s.wav `
  --root . --provider 'openvino:configs\openvino-cpu.config'
# metrics の fell_back_to_cpu が false、ログに Fallback to cpu が出ないこと

# GPU (UHD) 例
python -m asr_sherpa_lfm.harness .\testdata\fixtures\mic_clip_5s.wav `
  --root . --provider 'openvino:configs\openvino-gpu.config'
```

## Python だけの OpenVINO EP

suite 隣接ツール / `host_info` 用:

```powershell
.\scripts\windows\setup_openvino_ort.ps1
```

これは **sherpa の Zipformer セッションには効かない**（別 DLL）。

## 参照

- Upstream: [sherpa-onnx OPENVINO.md](https://github.com/k2-fsa/sherpa-onnx/blob/master/OPENVINO.md)
- ORT EP: [OpenVINO Execution Provider](https://onnxruntime.ai/docs/execution-providers/OpenVINO-ExecutionProvider.html)

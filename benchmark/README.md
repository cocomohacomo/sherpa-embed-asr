# Benchmark app（配布セット同梱）

Windows `D:\DX\asr-sherpa-lfm` および GitHub 配布物に含める **比較ベンチマークアプリ**です。

## 目的

| 軸 | asr-sherpa-lfm | whisper-diarization-suite（基準） |
|----|----------------|-------------------------------------|
| RTF / 壁時計 | ≤ 1.2 目標（VAD+ASR） | 同一 WAV で計測 |
| CER | < 0.1（Phase 2） | 同一正規化 |
| RSS | ライブラリ設計 ~1.2 GB | 同機比較 |
| Diarization | Phase 3（匿名 `spk_N`） | 定性比較可 |
| リアルタイム | simulate-streaming | 非対応項目は **N/A** |

基準リポ: https://github.com/cocomohacomo/whisper-diarization-suite  
Cursor environment（suite 側）: `e891a5ac-bd88-11f1-977f-f6b8f2fcf9b2`

## 配布セット内の位置

```text
asr-sherpa-lfm-dist/          # scripts/pack_distro.(sh|ps1) の出力
  bin/                        # asr_sherpa_lfm.dll / .so + demos
  include/                    # C ABI
  configs/
  models/                     # fetch 後に配置（巨大ファイルは別 DL）
  python/                     # 計測ハーネス
  benchmark/                  # ← 本アプリ
    run_benchmark.py          # CLI エントリ
    run_benchmark.ps1         # Windows ランチャ
    app/                      # 薄い UI / レポート生成
    ui/static/index.html      # ローカル結果ビューア（オフライン）
  docs/
```

## 使い方（Windows）

```powershell
cd D:\DX\asr-sherpa-lfm
.\scripts\windows\fetch_models.ps1
python -m pip install -e .\python
.\benchmark\run_benchmark.ps1 -Wav .\testdata\fixtures\sample_16k.wav
```

Suite と比較する場合（ローカルに clone 済み）:

```powershell
$env:WHISPER_DIARIZATION_SUITE_ROOT = "D:\DX\whisper-diarization-suite"
.\benchmark\run_benchmark.ps1 -Wav .\testdata\fixtures\sample_16k.wav -CompareSuite
```

## エントリポイント

| パス | 役割 |
|------|------|
| `benchmark/run_benchmark.py` | 公式 CLI（Zipformer パス必須） |
| `benchmark/run_benchmark.ps1` | Windows 配布用ラッパ |
| `benchmark/app/report.py` | JSON → HTML/CSV レポート |
| `python/asr_sherpa_lfm/compare_suite.py` | suite アダプタ |

## Suite 移植メモ（MVP）

2026-10-29 時点で本エージェントから `whisper-diarization-suite` GitHub へは **認証・可視性の都合で clone 不可**でした。  
そのため本ディレクトリは:

1. スイート想定 CLI パスを探索するアダプタ（`compare_suite.py`）
2. asr-sherpa-lfm 側の完全な計測パイプライン
3. 同一メトリクス表スキーマ

を先に配布セットへ載せています。スイート本体の UI/スクリプトが取得でき次第、`benchmark/app/suite_adapter.py` を実エントリに合わせて差し替えます（メトリクス列は維持）。

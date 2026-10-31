# Phase 14 — 長区間の途中確定・C ABI 移植・話者/句読点モデル改善

## 結論（2026-10-31）

| 項目 | 判定 |
|------|------|
| 長区間の途中確定（early commit） | **実装**。確定遅延 p90 **11.5 s → 5.3 s**、最大 18.4 → 6.9 s。CER は +0.0016（平均） |
| C ABI 移植 | **実装**。Phase 11–14 の Python 参照実装を C++ へ全移植。**同一音声で Python とイベント完全一致**（9 ファイル、最大 151 イベント） |
| 話者埋め込みモデル | **CAM++ へ変更**。EER 2.1 % → 0.5 %、埋め込み 2.3 倍速、40 → 28 MB。実音声 DER 0.128 → **0.089**、話者数は全ファイル一致 |
| 句読点モデル | **ポーズ考慮の語彙モデル**を追加（依存なし・CC0 学習）。「、」 F1 0 → 0.21–0.41、文中「。」 F1 0 → 0.64–0.85 |
| 性能維持 | CER: 早期確定以外は不変。DER: 重なりセット 0.294 → 0.294、重なり区間 0.431 → 0.416。**相槌ヒット 0.525 → 0.408 は後退**（後述） |

## 1. 長区間の途中確定（early commit）

Silero は `min_silence_duration`（0.25 s）の無音でしか区間を閉じないため、会議では 10–20 s の区間ができ、
区間内ピースは区間終端まで確定しなかった（遅延 p90 11.5 s）。

- 未確定発話が `early_commit_sec`（既定 8 s）を超えたら、ライブ端から `early_commit_guard_sec`（1 s）以上前の
  **最も静かな 0.12 s**（p90 − `early_commit_quiet_db`(35 dB) 未満）で切って確定。1.5 倍を超えたら強制
- 以降 VAD が区間を閉じたときは確定済み部分を除いて確定。判定はストリーム位置で間引くので
  ファイル / 実時間 / 並列で結果が同じ

| 設定 | 遅延 中央 / p90 / 最大（アルゴリズム遅延、全 10 会議ファイル） | 平均 CER（JSUT/Reazon/CV 700 発話） |
|------|------|------|
| 無効 | 0.99 / 11.53 / 18.37 s | 0.0914 |
| 8 s, 25 dB | 1.82 / 5.32 / 6.87 s | 0.0962（+0.0048） |
| **8 s, 35 dB（既定）** | 1.82 / 5.32 / 6.87 s | **0.0930（+0.0016）** |
| 10 s, 35 dB | 1.71 / 7.11 / 8.87 s | — |
| 12 s, 25 dB | 1.65 / 8.74 / 10.87 s | 0.0917（+0.0003） |

CER を一切動かしたくない場合は `early_commit_sec=12`。

## 2. C ABI 移植（`src/`）

| Python 参照 | C++ |
|-------------|-----|
| `pipeline.PcmRing`・VAD 連続投入（Phase 11 のドリフト修正）・パッド・プリロール | `engine.cpp` `PcmRingNative` / `PushPcm` |
| early commit | `Engine::MaybeEarlyCommit`（numpy `convolve(...,"same")` の窓位置まで一致） |
| `OnlineSpeakerClusterer`（変化検出・短区間規則・sticky・soft cap・端トリム） | `diarization.cpp`（sherpa C API `SpeakerEmbeddingExtractor`） |
| segmentation-3.0（NumPy） | `segmentation.cpp`（最小 protobuf リーダ＋順伝播、NumPy と最大誤差 6e-5・argmax 100 % 一致、**RTF 0.031**＝NumPy の 3.5 倍速） |
| 重なり・相手話者・相槌ピース | `ApplySegmentation` |
| `events.SpeakerTurnMerger`（相槌吸収）・`textpost`・句読点モデル | `turns.cpp` |
| ASR 0.3 s 未満パディング | `Engine::RunAsr` |

ABI 互換の拡張:

- `AsrEvent` 末尾に `speech_t0_sec / speech_t1_sec / overlapped / backchannel / raw_text / other_spk_id` を追加（既存読み手は無視可能）
- `ASR_EVENT_OVERLAP = 8`（`spk_id`=相手、`other_spk_id`=主話者）
- `asr_engine_create_ex(config, "key=value;...")`（`AsrConfig` を伸ばすと C# など呼び出し側確保の構造体で ABI が壊れるため文字列で拡張）
- 既定 provider を `cpu` に統一（OpenVINO は `openvino:<cfg>` で opt-in。README の方針と一致）
- C#: `NativeTypes.cs`（構造体・`Overlap`・新プロパティ）、`NativeMethods.asr_engine_create_ex`、`AsrEngineOptions.ExtraOptions`
  （この環境に dotnet が無くコンパイル未確認。C 構造体と同順・同型で追記）

同等性: `apps/asr_events_jsonl` と Python（逐次）を同設定で比較する `python/tests/test_native_abi.py`。
mic_clip / JA test wav / JSUT×3 / Reazon×3 / 会議 3 本で final・speaker・overlap・turn が**完全一致**。

未移植: Python の並列バックエンド（`_ParallelFinalizer`）・spill / セッション層・用語辞書。ネイティブは逐次
（104 s の会議で 18.1 s・RSS 547 MB、Python 逐次 17.8 s / 並列 12.8 s）。

## 3. 話者埋め込みモデル

実音声（sr-data 7 話者 + pyannote）1.5 s 単独窓での同一/別話者分離と速度:

| モデル | d′ | EER | 埋め込み RTF | サイズ |
|--------|---:|----:|------:|------:|
| ERes2Net base（旧既定） | 4.07 | 2.1 % | 0.050 | 40 MB |
| **CAM++ zh-cn（新既定）** | **5.10** | **0.5 %** | **0.022** | **28 MB** |
| CAM++ zh/en advanced | 5.42 | 1.5 % | 0.022 | 28 MB |
| ERes2NetV2 | 5.02 | 0.4 % | 0.116 | 71 MB |
| ERes2Net large | 4.23 | 1.7 % | 0.151 | 116 MB |
| TitaNet small | 3.54 | 5.0 % | 0.019 | 40 MB |
| WeSpeaker CNCeleb ResNet34 | 4.37 | 2.2 % | 0.040 | 27 MB |
| WeSpeaker VoxCeleb CAM++ / ResNet34 | 1.87 / 1.49 | 16 / 25 % | 0.02 / 0.04 | 29 / 27 MB |

JA の確認（JSUT 単一話者 vs Common Voice 他話者）でも CAM++ は d′ 11.96（旧 9.64）。
CAM++ は余弦の尺度が異なるため再較正: `similarity_threshold` 0.35 → **0.45**、`sticky_similarity` 0.20 → **0.30**、
`min_new_speaker_sec` 1.0 → **0.6**。

E2E（`der_eval --regions`、segmentation 有効）:

| セット | 指標 | ERes2Net | **CAM++** |
|--------|------|------:|------:|
| 実音声 5 本（重なりなし） | DER | 0.128 | **0.089** |
| | 話者数 | 7/8, 5/7 など過検出 | **全一致** |
| pyannote 実会話 | DER | 0.510 | 0.500 |
| 重なり＋相槌 4 本 | DER | 0.294 | 0.294 |
| | 重なり区間 DER | 0.431 | **0.416** |
| | 重なり P / R | 0.81 / 0.57 | 0.81 / **0.60** |
| | 相槌（≤1 s）話者ヒット | **0.525** | 0.408 |

相槌ヒットの後退: 0.3–0.8 s の断片で CAM++ の埋め込みが主話者寄りになりやすい。`min_new_speaker_sec=0.6` で
0.373 → 0.408 まで戻した。相槌重視なら `embedding_model` に ERes2Net を指定（閾値 0.35/0.20/1.0）。

## 4. 句読点モデル（`punct_model.py` / `turns.cpp`、`configs/punct_ja_cv.tsv`）

Zipformer は句読点を出さず、従来は文末の「。」「？」のみ。

- **語彙**: 文字 n-gram 計数（左 2 字・右 1 字 → 左 1・右 1 → 左 2 → 左 1 にバックオフ）で P(なし/、/。)
- **音響**: sherpa のトークン開始時刻から境界のポーズ長 → 対数オッズに加点
- **文末モデル**: P(文末 | 左 1–3 字) で文中「。」と、VAD が文中で切ったピース末尾の「、」（十分な証拠がある時のみ）
- 学習: Common Voice ja 文（**CC0**、評価 200 行除外、4,283 文、枝刈り後 610 KB）。`scripts/train_punct_model.py`
- 閾値は dev 分割（JSUT 150 + CV 100 + Reazon 100、文中「。」は 2 文連結）で調整し、残りで評価

保持データ評価（ASR 出力に対し、文字アラインメント後の境界で比較）:

| | 「、」 P / R / F1 | 文中「。」 F1（2 文連結） |
|---|---|---|
| JSUT | 0.40 / 0.42 / **0.41**（旧 0） | **0.85**（旧 0） |
| CV | 0.24 / 0.72 / **0.36**（旧 0） | — |
| Reazon | 0.13 / 0.55 / **0.21**（旧 0） | **0.64**（旧 0） |

ストリーミング E2E（VAD 分割あり）での文末記号: JSUT 正解率 0.99 → 0.98、Reazon 0.73 → 0.66
（VAD 分割点の「、」化の副作用。`final_comma=False` で旧動作）。Reazon は TV 音声で参照の読点が少なく適合率が低い。
`punctuation`: `model`（既定）/ `rule` / `off`。モデルファイルが無ければ `rule` に自動で落ちる。

## 5. 測定副産物: 実 JA の CER（ストリーミング E2E、700 発話）

| | JSUT | Reazon | CV |
|---|---:|---:|---:|
| 全発話一括デコード（参考） | 0.074 | 0.051 | 0.053 |
| ストリーミング（early commit 無効） | 0.081 | 0.132 | 0.062 |
| ストリーミング（既定） | 0.081 | 0.136 | 0.062 |

**Reazon のストリーミング CER（0.13）が CER ゲート 0.1 を超える**。主因は VAD の 0.25 s 無音分割で文脈が切れること
（1 発話平均 1.44 区間）。Phase 11 の VAD 投入修正でも 0.125 → 0.137 に変化している（旧バグがリードインを
余分に与えていた）。`vad_speech_pad_sec=0.5` は Reazon を悪化させた。次フェーズの課題（区間結合デコード、
`min_silence_duration` と early commit の組合せ再調整）。

## 残課題

- Reazon ストリーミング CER 0.13（上記）
- 相槌ヒット（CAM++ で 0.525 → 0.408）
- ネイティブの並列バックエンド・spill・用語辞書、C# のビルド検証（dotnet 環境）
- 実会議 JA 音声（話者ラベル付き）と目標 PC での再計測

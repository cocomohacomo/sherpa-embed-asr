# 話者の声の特徴量モデル（ERes2NetV2 は精度優先の設定として）

話者分離の声の特徴量（埋め込み）モデルを、同梱できる 4 つで比べた。C++ エンジン、話者の数え過ぎ対策
（docs/DIAR_OVERCOUNT.md）を入れた既定値。取り違え = DER の confusion / 参照の発話時間（左が処理中のラベル、
右が会議終了時の振り直し後）。

| モデル | 2 分の会議 10 本（終了時の人数／正解 35・取り違え） | 3 人・14.5 分 | 4 人・18.7 分 | 4 人・17.6 分 |
|---|---|---|---|---|
| **CAM++ zh-cn（既定）** | 38 人・25.0% / 9.8% | 5/4 人・7.2% / 2.1% | 8/7 人・12.8% / 3.8% | 6/6 人・12.7% / 9.0% |
| CAM++ zh_en advanced | 38 人・21.9% / 11.3% | 6/5 人・12.0% / 2.5% | 7/6 人・13.5% / 4.3% | 7/6 人・11.1% / 9.3% |
| **ERes2NetV2 zh-cn（精度優先）** | 36 人・23.2% / 9.1% | 5/3 人・9.7% / 2.0% | 5/5 人・8.0% / 3.0% | 8/7 人・12.7% / 7.4% |
| WeSpeaker ResNet34（英語） | 19 人・41.5% / 49.5%（使えない） | | | |

目標機の実音声 DER セット（`eval der`、35321e1）:

| file | CAM++ 処理中 / 振り直し後 | ERes2NetV2 処理中 / 振り直し後 |
|---|---|---|
| 7spk_s3 | 0.075 / 0.162 | 0.077 / **0.077** |
| 7spk_s4 | 0.075 / 0.143 | 0.075 / **0.056** |
| 3〜5spk・pyannote | 同等 | 同等 |

**速度（目標機、7spk_s4、108 秒）**: CAM++ RTF 0.53（話者分離 25.6 秒）、ERes2NetV2 **RTF 1.31**（74.5 秒）。
実時間を超えるため既定にはしない（一度既定にした 35321e1 は戻した）。

## 使い方
- 精度優先（ファイル処理向け）: `configs/asr_diarization_accurate.json`（`diarization.embedding_model` に ERes2NetV2）。
- 取得: `ASR_FETCH_EMBEDDING=1 ASR_EMB_URL=https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx scripts/fetch_models.sh`
  （Windows は `$env:ASR_EMB_URL` を付けて `scripts\windows\fetch_models.ps1`）。

## 次の候補
ERes2NetV2 の精度を実時間で得るには、処理中は CAM++、会議終了時の振り直しだけ ERes2NetV2 で区間を埋め直す
（振り直しは区間ごとの埋め込みを使い直すので、長い区間だけ ERes2NetV2 で計算し直す）方式が考えられる。未実装。

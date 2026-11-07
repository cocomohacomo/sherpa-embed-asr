# Phase 20: DER / RTF 改善（oed 統合 + コア frame refine）

ゲート: **DER &lt; 0.2**（`score_final_collar`）・**RTF &lt; 0.2**（`rtf_e2e_file`）。

## 方針（検証結果に基づく）

| 施策 | RTF | DER | 既定 |
|---|---|---|---|
| 識別層（`diarization.backend=oed`） | ±0 | 声紋ありで改善 | Python 評価の opt-in（native 非対応） |
| ORT 学習時フロント（`diarization.embedder=ort`） | 第二 ORT | 本機 JVNV では悪化 | 製品ホストでは無視 |
| frame refine / seg change split | 軽微 | ファイルで改善 | Python 評価専用（既定 OFF） |
| ERes2NetV2 常時 | **破壊的**（目標機 ~1.3） | ↑ | しない |

製品ホストの埋め込みは sherpa-onnx の CAM++（ORT 1 本）のみ。`embedder=ort` は
ホスト `OnlineSpeakerClusterer` では読まない。診断の `ort_coexistence()` は
残る（pip ORT を誤って載せていないかの確認用）。

## ホスト変更

- `build_diarizer` ファクトリフック + `final` の `speaker_info`（0001 パッチ）
- `diarization.frame_refine` / `seg_change_split` / `embedder` / `backend`（`config_schema.json`）
- `diarization/refine.py`（segmentation-3.0 フレームの分割・発話詰め）
- プロファイル: `configs/asr_diarization_der.json`
- ゲート: `scripts/eval_der_rtf_gate.py`

## 計測（この環境でゲート通過）

```bash
# 依存（oed は隣接クローンを想定・任意）
python -m pip install -e ./python
python -m pip install -e "../onnx-embed-diarization[sherpa,ort,eval]"
# oed 評価で pip ORT を使うときだけ。ホスト製品経路は sherpa 同梱 ORT のみ。
python -m pip install "onnxruntime==1.28.0"

# 一括（JVNV取得 → 会議合成 seed=42 → ゲート）
bash scripts/run_der_rtf_gate.sh
```

| セット | fair DER（平均 / 最大） | RTF e2e（平均 / 最大） | 結果 |
|---|---|---|---|
| JVNV 会議 6 本（`seed=42`、`--expected-from-rttm`） | **0.095 / 0.197** | **0.189 / 0.195** | **PASS** |

ゲート定義: `score_fair_final`（発話詰め参照 + collar 0.25 + flush relabel）&lt; 0.2、かつ `rtf_e2e_file` &lt; 0.2。

実測メモ:
- 本機 Windows では `embedder=ort` が JVNV で confusion を悪化させたため、プロファイルは `host` 既定。
- `change_threshold=0.40` が過分割抑制に効いた。
- `frame_refine` は miss を増やす例があり、本ゲートでは OFF。
- seed=17 の meet03 は fair DER≈0.24 の外れ値。ゲート公式セットは seed=42。

声紋識別（Python 評価）: `"backend": "oed"` + `OED_PROFILES` / `OED_CALIBRATION`。
native / C# 製品経路にはまだ出ない。
oed 既定の校正は `configs/calibration/sherpa-campp-zh-host-default.json`（Vox フィット）。
日本語 JVS フィット `sherpa-campp-zh-host-ja.json` は opt-in（下表）。

## 日本語 ECE（CAM++ host / sherpa 抽出器）

JVS parallel100（50 話者 × 8 発話、JVNV と非重複、16 kHz）で duration-aware `beta` を再学習。
非正則化は JVS hold-out ECE 0.019 だが JVNV（感情）へ過信する。Vox 方向の ridge で
JVS 上 Vox より良い最大 λ（300）を採用した。

```bash
python scripts/prepare_jvs_spk.py          # .cache/eval/jvs_spk/<spk>/*.wav
python scripts/fit_ja_calibration.py       # JA JSON + oed へコピー
python scripts/eval_jvnv_ece.py            # Vox vs JA on JVNV
python scripts/eval_calib_meeting.py       # 長会議 DER / RTF / 確定 / 誤名
```

| 指標 | Vox（既定） | JA（λ=300） | 目標 |
|---|---|---|---|
| JVNV ECE 全長 | 0.098 | **0.087** | ≤ 0.03 |
| JVNV ECE 1.5 s | 0.111 | **0.106** | Vox より改善 |
| JVNV Cllr 全長 | 0.363 | **0.347** | — |
| strict 判定時誤り 全長 | 3.8% | **3.2%** | ≤ 3.8% |
| strict カバレッジ 全長 | **65%** | 30% | 維持または増 |
| 長会議 fair DER（flush） | **0.069** | 0.072 | 悪化させない |
| 長会議 ライブ DER | **0.087** | 0.163 | — |
| 長会議 e2e RTF | **0.191** | 0.209 | &lt; 0.2 かつ同等 |
| 確定率（発話時間） | **59%** | 24% | — |
| 誤名（発話時間） | 0.15% | **0.0%** | ≤ 0.5% |

製品既定は **Vox のまま**。JA は ECE / 誤名はわずかに良いが、確定率が落ちて
ライブ DER とカバレッジが悪化する。JVS 読み上げと JVNV 感情・会議のドメイン差が原因。
opt-in: `OED_CALIBRATION=configs/calibration/sherpa-campp-zh-host-ja.json`。

## 残作業

- 会議に近い日本語多話者（読み上げ以外）での校正再フィット（JVS では ECE 目標 0.03 とカバレッジを同時に満たせない）
- 声紋のホスト統合はロードマップ（native C ABI）。frame refine / `embedder=ort` は製品 native へ移植しない

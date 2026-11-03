# Phase 11 — ライブラリ構成の検証と話者分離パイプライン最適化

## 結論（2026-10-31）

| 項目 | 判定 |
|------|------|
| 主因の特定 | **VAD 区間の話者混在**。Silero は短いポーズ越しのターンを 1 区間に結合（実音声評価: 31 ターン → 6–11 区間、大半が複数話者）。区間ごとに 1 ラベルでは DER が下がらない |
| 対策 | **区間内話者変化検出**（1.5 s 窓 / 0.75 s hop の埋め込み比較 → 最も静かなフレームで切断 → ピース毎に ASR + 話者割当） |
| 実音声 DER（E2E, `--hyp-source asr`） | **0.733 → 0.195**（平均, 6 ファイル） |
| 合算 RTF（CPU 4 core） | 0.11–0.19 → **0.12–0.17**（ゲート < 1.0 維持） |
| 製品 diar 既定 | **embedding 維持**（Phase 8 系を拡張）。community-1 は引き続き opt-in |
| 無効化 | `diarization.change_detection=false` / `der_eval --no-change-detection`（切る位置は現在、近くの間の中だけ: `change_cut=pause_only`。単語の途中で切って二重認識を生んでいたため。[DIAR_CHANGE_SPLIT.md](DIAR_CHANGE_SPLIT.md)） |

## 評価データ（ローカルのみ・非コミット）

合成 fixture（ピッチ変換）は Silero がほぼ音声と判定しない（ja_meeting 24.7 s 中 ~1.8 s）ため
DER は miss が支配し、話者分離の調整に使えない。Phase 11 では **実音声**で計測した。

| 名前 | 内容 | 作り方 |
|------|------|--------|
| `real_voice_{3,4,5,7}spk_s*` | 実在 7 話者の録音（[csukuangfj/sr-data](https://github.com/csukuangfj/sr-data)）を 0.12–0.9 s ギャップで交互に連結した会議風音声 + RTTM | `scripts/make_real_voice_meeting.py` |
| `pyannote_sample` | 実会話 30 s・2 話者・重なりあり（pyannote-audio `tutorials/assets/sample.{wav,rttm}`） | そのまま |

```bash
git clone --depth 1 https://github.com/csukuangfj/sr-data /tmp/sr-data
python scripts/make_real_voice_meeting.py --clips /tmp/sr-data --out-dir benchmark_out/real_voice --speakers 3 --seed 1
python scripts/make_real_voice_meeting.py --clips /tmp/sr-data --out-dir benchmark_out/real_voice --speakers 4 --seed 2
python scripts/make_real_voice_meeting.py --clips /tmp/sr-data --out-dir benchmark_out/real_voice --speakers 5 --seed 5 --gap-min 0.15 --gap-max 0.6
python scripts/make_real_voice_meeting.py --clips /tmp/sr-data --out-dir benchmark_out/real_voice --seed 3
python scripts/make_real_voice_meeting.py --clips /tmp/sr-data --out-dir benchmark_out/real_voice --seed 4 --gap-min 0.12 --gap-max 0.4
```

参照ラベル上の埋め込み幾何（3D-Speaker ERes2Net, 1.5 s 窓）: 同一話者 cos 平均 ≈0.49（p10 ≈0.32）、
別話者 平均 ≈0.05（p99 ≈0.25）。pyannote_sample は同一 ≈0.45 / 別 ≈0.31 で**分離不能**（後述）。

## 計測（E2E `der_eval --backend embedding`, CPU）

| ファイル | 旧 DER (spk) | 変化検出なし\* | **Phase 11** (spk) | 合算 RTF |
|----------|-------------:|---------------:|-------------------:|---------:|
| real_voice_3spk_s1 | 0.537 (2/3) | 0.462 | **0.097** (3/3) | 0.115 |
| real_voice_4spk_s2 | 0.817 (1/4) | 0.761 | **0.160** (4/4) | 0.125 |
| real_voice_5spk_s5 | 0.786 (4/5) | 0.819 | **0.144** (7/5) | 0.134 |
| real_voice_7spk_s3 | 0.905 (2/7) | 0.879 | **0.133** (8/7) | 0.123 |
| real_voice_7spk_s4 | 0.816 (1/7) | 0.814 | **0.126** (8/7) | 0.143 |
| pyannote_sample | 0.533 (1/2) | 0.510 | 0.510 (1/2) | 0.168 |
| **平均** | **0.733** | 0.708 | **0.195** | |

\* Phase 11 の他の変更（無パッド区間・端無音トリム・短区間規則）はそのまま、分割のみ無効。
**改善のほぼ全量が区間内分割**による。

パラメータ掃引（`scripts/phase11_diar_sweep.py`、VAD + 埋め込みのみで高速）:

| 変数 | 範囲 | 所見 |
|------|------|------|
| `change_threshold` | 0.20 / 0.25 / **0.30** | 0.30 が一貫して最良（0.2 は分割不足） |
| `similarity_threshold` | 0.30 / **0.35** / 0.40 | 差は ±0.01 以内 → Phase 8 値維持 |
| `sticky_similarity` | **0.20** / 0.30 | 差小 |
| `trim_silence_db` | 0 / **30** | 平均 0.256 → 0.199（ブリッジされたポーズの FA 削減） |
| `min_new_speaker_sec` | 0 / **1.0** | 過検出話者を 1 つ削減（5spk: 8→7） |

## 変更点

### 話者分離（`python/sherpa_embed_asr/diarization.py`）

- `OnlineSpeakerClusterer.label_segment(pcm, t0, sr) -> list[SpeakerPiece]`
  - 区間 ≥ 2.25 s で 1.5 s 窓埋め込みを計算、境界の左右 2 窓平均の cos < `change_threshold` を候補に、
    低い順に `min_piece_sec` 間隔で採用、±hop/2 内の最小エネルギー 20 ms フレームへスナップ
  - ピース埋め込みは内部窓の平均（追加推論なし）。分割後のピースは sticky 不可（直前話者に戻さない）
  - 隣接同一話者は結合。`speech_start/end` は端の無音（p90 − 30 dB 未満）を除いた発話範囲
- `assign_embedding()` を分離。短区間（< 1.0 s）は新話者を作らず最近傍へ、< 0.8 s は重心更新なし。
  重心は**発話秒数で重み付け**
- **バグ修正**: モデル埋め込み（512 次元）失敗時に帯域フィンガープリント（32 次元）へ落ちると
  `np.dot` が例外 → `assign()` が落ちていた。次元不一致は gap/new へフェイルオープン。
  フェイルオープン種（ゼロ重心）は最初の実埋め込みを採用

### パイプライン（`python/sherpa_embed_asr/pipeline/`、当時は `pipeline.py`）

- **`PcmRing`**（numpy 有界リング）: 旧 `list[float]` は毎チャンク `ring[drop:]` で ~20 s 分の
  Python float をコピーしていた。ASR のみ経路で RTF 0.059 → 0.041（real_voice_3spk）
- **VAD 入力ドリフト修正**: 旧実装は VAD 区間 pop 毎に `_buffer.clear()` で未投入サンプル
  （≤ 511）を捨て、VAD の `seg.start` と絶対サンプル位置がずれていった（長時間会議で累積）。
  VAD はリングから連続投入するように変更
- 話者分離には **パッド無しの VAD 区間**を渡す（旧: 前後 0.35 s パッド込み → 隣接話者音声混入 + FA）
- 区間をピースに分け**ピース毎に ASR**（外側ピースのみ ASR パッド保持、内側は無音点で厳密切断）。
  1 つの final = 1 話者になり、トランスクリプトと話者ラベルが一致
- `final` に `speech_t0/speech_t1` を追加（`t0/t1` は従来どおり ASR 範囲）。`speaker` / `turn`
  イベントは発話範囲を使用
- `build_diarizer(config)`・`AsrHarnessConfig.diarization_config()` にバックエンド選択を集約。
  `resolve()` は `dataclasses.replace` 化（全フィールド手書きコピーを廃止 → 新設定の取りこぼし防止）

### その他

- `community1/labeler.py`: 保留 PCM を numpy 化（`list.extend(tolist())` の O(n²) 解消）
- `dll_guard`: 非 Windows でも `ov_opt_in` を返す（CI の unittest が Linux で失敗していた）
- バージョン整合: `__version__` / pyproject を 0.5.0 に

## アーキテクチャ検証メモ（未対応・要判断）

| 所見 | 影響 | 提案 |
|------|------|------|
| ネイティブ C ABI の `src/diarization.cpp` は帯域フィンガープリントのみ（埋め込みモデル無し、閾値 0.55、Phase 8/11 未反映） | C#/DX 経路の話者品質が Python 計測値と乖離 | sherpa-onnx C API `SpeakerEmbeddingExtractor` を組込み、`label_segment` 相当を移植（別フェーズ） |
| `benchmark/tests` が `whisper_diarization_suite.types.AsrSegment` 未同梱で収集エラー | ベンチ UI テストが走らない（CI 対象外） | suite export の再同期 |
| Python ハーネスと C++ エンジンで VAD/パッド/分割ロジックが二重実装 | 仕様乖離 | 上記移植時に Python を参照実装として固定 |

## 既知の限界

- **pyannote_sample（実会話・重なり・1–2 s の早い交替）は 1 話者のまま**。ERes2Net（zh-cn 学習）
  では同一/別話者の窓類似度が重なり（≈0.45 vs ≈0.31）、閾値調整で解けない。重なり区間は
  単一ラベル方式では原理的に miss/confusion が残る → 重なり検出は community-1 opt-in の領分
- 評価音声のギャップはデジタル無音なので端トリムの効果は実収録より大きく出ている可能性
- 実会議 JA WAV+RTTM（ユーザー提供）での再計測は引き続き必要
- 分割で窓埋め込みが増え diar wall は概ね 1.2–1.4 倍（合算 RTF への影響は < 0.03）

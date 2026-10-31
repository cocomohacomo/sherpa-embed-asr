# Phase 12 — Suite 上位互換の検証（重なり・相槌・ストリーミング・DLL）

## 結論（2026-10-31）

| 問い | 判定 |
|------|------|
| Suite の課題「重なり」を解決したか | **大幅改善**。Suite は重なりを時刻だけ載せ ASR 区間に 1 話者。本ライブラリは重なり区間に **相手話者 ID** まで付与（overlap 検出 P 0.81 / R 0.57、重なり区間 DER 0.60 → 0.43） |
| Suite の課題「相槌」を解決したか | **改善**。相槌の話者正解率 0.24 → 0.53、相槌でターンを切らない（`absorb_backchannel` 既定オン。Suite 既定オフ） |
| ストリーミング性能 | **Suite より明確に上**。final 遅延 中央値 1.1 s（Suite は 30 s 窓 + 処理）。合算 RTF 0.18–0.22（CPU 4 コア） |
| CPU 既定で外部依存なし | **達成**。既定経路のネイティブは sherpa-onnx（同梱 ORT）+ NumPy のみ。重なり用 segmentation も **NumPy 実装**（第 2 の ORT を読まない） |
| Suite 既知の DLL エラーを反復しないか | **既定経路は構造的に回避**。opt-in（community-1）は ORT 版数照合で事前拒否 → embedding へフォールバック |
| **全スペックで Suite 上位互換か** | **まだ No**。セッション堅牢性（録音・ジャーナル・再接続・退避・一時停止）とテキスト後処理（句読点・辞書）が未実装。下の差分表 |

## Suite 機能との対照表

凡例: ◎ 上回る / ○ 同等 / △ 部分 / × 未実装 / — 対象外（Whisper 固有）

| 領域 | Suite | 本ライブラリ | 判定 |
|------|-------|--------------|------|
| ASR | Whisper large-v3-turbo OV（GPU 優先）/ CT2 | Zipformer JA int8（sherpa、CPU 既定、OV opt-in） | ◎ CPU RTF・遅延 |
| 確定までの遅延 | 30 s 窓（最大 窓長 + 処理） | VAD 終端で確定、中央値 1.1 s、partial 200 ms | ◎ |
| 話者分離 既定 | community-1（pip ORT） | ERes2Net 埋め込み + 区間内変化分割（sherpa ORT） | ○（実音声 DER 0.19） |
| 重なり | `overlapped` / `overlap_ranges`（時刻のみ） | 同フィールド + `overlap_speakers` + `overlap` イベント（相手話者） | ◎ |
| 相槌 | `absorb_backchannel` 既定オフ、幻覚判定から除外 | 既定オン、相槌ピース分割、`backchannel` フラグ、最近傍割当 | ◎ |
| 発話まとめ | `TurnEvent` opened/updated/closed、`merge_speaker_turns` | 同じ意味論（`closed` 発行、ASCII 空白規則、バッチ版） | ○ |
| 非同期セッション | `StreamingSession`（push 即戻り、退避、縮退） | `StreamingSession`（push 即戻り、無音置換、2 段縮退、例外再送出） | △ 退避（spill）なし |
| マイク取り込み / 再接続 | `LiveTranscriber`、`ReconnectingStream` | bench 側のみ（vendored） | × ライブラリ API なし |
| 録音 WAV / ジャーナル / recover | あり | なし | × |
| 一時停止 / 入力レベル | あり | bench のみ | × |
| 句読点 / 用語辞書 / 正規化 | CRF・MeCab・辞書補正 | なし（LFM 非同期 polish は opt-in） | × |
| 幻覚対策（再復号・定型句・反復） | あり | — | —（Zipformer は Whisper 型幻覚が少ない） |
| エラー型 / 警告コード | `SuiteError` 階層、`Diagnostic` | `metrics` イベント + 警告文字列 | △ |
| 評価（CER / DER / 領域別 DER） | あり | 同式 + 相槌ヒット率 + 実音声生成器 | ◎ |
| C ABI / C# | なし | あり（ただし diar は旧式、Phase 11 参照） | ◎/△ |
| 配布 | embeddable Python、bundle 検証 | `pack_distro`、fetch スクリプト | △ |

## 実装したもの

### 1. 重なり: segmentation-3.0 の NumPy 実装（`segmentation.py`）

- sherpa-onnx 配布の `sherpa-onnx-pyannote-segmentation-3-0/model.onnx`（MIT, © CNRS, 6 MB）を
  **最小 protobuf リーダ**で読み、SincNet → 4×BiLSTM(128) → 線形 → 7 クラス powerset を NumPy で順伝播
- onnxruntime と **最大誤差 7e-5、フレーム argmax 一致 100%**（`NumpySegmenterTests`）。10 s で RTF 0.035
- `onnx` / pip `onnxruntime` どちらも不要 → 低リソース機に追加依存なし、DLL 衝突なし
- 区間内で 2 話者フレームが続く範囲（≥ 0.2 s）→ `overlaps`。相手話者は segmentation の局所話者の
  単独フレームを埋め込み → 既知話者で主話者以外の最類似。既知話者が 1 人だけなら相手 `None` で範囲のみ（Suite 互換）

試して捨てたもの: 埋め込み窓の「上位 2 話者が近い＝混合」ヒューリスティック。オラクル重心では
FP 2% / 再現 65% だったが、オンライン重心では **P ≈ 0.1 / R ≈ 0.05** で DER 悪化 → 既定オフ（`overlap_detection`）。

### 2. 相槌

- segmentation の局所話者が区間内で 0.25 s 以上**単独で**入れ替わる短い走行を「相槌ピース」として分割し、
  主話者以外の最近傍既知話者を付与（その声が主話者より相手に近いときだけ）
- 1 秒未満のピースは sticky（直前話者）ではなく**類似度最近傍**へ（聞き手の「はい」を話し手に渡さない）
- `SpeakerTurnMerger`: 他話者の短い相槌は独立した閉じたターンとして出し、話し手のターンは開いたまま
  （`opened`/`closed` → 続きは `updated`）。`TurnOptions(absorb_backchannel=False)` で Suite 既定動作
- `final` / `speaker` / `turn` に `backchannel`、`final` に `overlapped` / `overlap_ranges` / `overlap_speakers`

### 3. ストリーミング: `StreamingSession`（`session.py`）

- `push()` はキューに積んで即戻る（音声コールバックから呼べる）。作業スレッドで `push_pcm`
- バックログ上限超過は **同じ長さの無音に置換**（時刻を保つ）、`audio_dropped`
- 縮退: バックログ > `shed_seconds`（既定 8 s）で partial と segmentation を停止、> 2 倍で話者割当も停止、
  半分未満で復帰（`load_shedding` / `load_restored`）
- コールバック例外で止めない（`callback_failures`）。作業スレッド例外は `stop()` から再送出

### 4. DLL / 依存（`native_runtime.py`）

| Suite の既知障害 | 本ライブラリ |
|------------------|--------------|
| wx の古い `msvcp140.dll` が先に載り onnxruntime 初期化失敗 | bench は wx より先に `dll_guard` で sherpa ORT と VC++ をフルパス先読み（既存）。ライブラリは wx を読まない（テストで保証） |
| 2 つの `onnxruntime.dll`（先勝ち） | 既定経路は **sherpa 同梱 ORT のみ**。community-1 は `ort_coexistence()` が `OrtGetApiBase()` で sherpa ORT 版数、メタデータで pip 版数を（import せず）比較し、Windows で pip の方が新しければ**読み込む前に拒否** → embedding + `diarization_warnings` |
| OpenVINO GPU error 127 / OpenCL ICD | CPU 既定。OV EP は `SHERPA_ONNX_OPENVINO=1` の opt-in のみ |

この環境の実測: sherpa-onnx 2.0.1 同梱 ORT **1.28.2**、pip onnxruntime **1.29.0**。Windows ならまさに
衝突する組み合わせ（Linux は各 wheel が私有コピーで共存可を確認）。community-1 を使う場合は
`onnxruntime==1.28.2`（≤ 1.28.x）に揃える。`host_info` も pip ORT を無条件 import しなくなった。

### 5. 修正したバグ

- 相槌分割で極小ピースが生じると Zipformer が `Invalid input shape {1,80}` で例外 → `push_pcm` ごと停止していた。
  ASR は 0.3 s 未満を無音パディング、デコード例外は `asr_decode_failed` 警告で継続
- `host_info` の `openvino_default: True`（実際は CPU 既定）

## 計測（CPU 4 コア、E2E `der_eval --regions`）

重なり + 相槌セット（実在 7 話者、重なり確率 0.3・相槌確率 0.5、`make_real_voice_meeting.py --overlap-prob 0.3 --backchannel-prob 0.5`）:

| | Phase 11 | **Phase 12** |
|---|---:|---:|
| DER | 0.328 | **0.294** |
| 単独区間 DER | 0.232 | 0.236 |
| 重なり区間 DER | 0.600 | **0.431** |
| 重なり検出 P / R | 0 / 0 | **0.81 / 0.57** |
| 相槌（≤1 s）話者ヒット | 0.24 | **0.53** |
| 合算 RTF | 0.11 | 0.20 |

重なりなしセット（Phase 11 と同じ 6 本）: DER 0.195 → **0.191**（劣化なし）、合算 RTF 0.12–0.17 → 0.18–0.33。

実時間投入（`StreamingSession`、35 s）: final 遅延 中央値 1.06 s / p90 5.7 s / 最大 7.5 s。
長い遅延は VAD が結合した長い区間の中のピース（区間終端まで確定しない、最大 `max_speech_sec`=20 s）。

## 残課題（上位互換までの差分）

1. **セッション堅牢性**: 録音 WAV・ジャーナル/recover・マイク再接続・一時停止・spill-to-disk（Suite の `LiveTranscriber` 相当）
2. **テキスト後処理**: 句読点・用語辞書（Zipformer 出力は句読点なし）
3. **エラー型**: `SuiteError` 相当の例外階層と `Diagnostic(code, …)`
4. **ネイティブ C ABI**: 埋め込み・変化分割・segmentation が未移植（Python が参照実装）
5. 長区間内ピースの確定遅延（区間途中での確定、`max_speech_sec` 調整）
6. 実会議 JA 音声での再計測（実会話 pyannote サンプルは 1 話者のまま。ERes2Net の限界）

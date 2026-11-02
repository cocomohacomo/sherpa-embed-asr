# Phase 19 — 会議中の話者自動修正・書き起こしの書き出し・配布パッケージ

## 結論（2026-11-02）

| 項目 | 結果 |
|------|------|
| 会議中の話者自動修正 | 30 秒ごとに話者全体を分類し直し、話者の基準（プロトタイプ）を作り直して以後の判定に使う。**長い日本語会議（17.6 分）の会議中 DER 0.544 → 0.241**、序盤を除いた後半 2/3 は **0.561 → 0.207**。短い 10 本でも会議中 0.444 → 0.427、話者別 CER 0.667 → 0.609。中国語・英語の 10 本は 0.157 → 0.157 |
| 会議後の最終修正 | 長い会議 0.249 → **0.222**、短い 10 本 0.301 → 0.292（話者別 CER 0.356 → 0.332） |
| 書き起こしの書き出し | JSON（文字ごとの時刻つき）・SRT・WebVTT・テキスト。修正後の話者で出す。Python（`engine.transcript`）と C ABI（`asr_engine_export`）でバイト単位まで同一 |
| 文字ごとの時刻 | final イベントで公開。Python は `chars`、C は `char_times` / `char_count`、C# は `CharTimes` |
| 配布パッケージ | `scripts/pack_distro.sh` で配布フォルダと `sherpa-embed-asr-0.13.0-phase19-linux-x86_64.tar.gz`（174 MB、sha256 つき）を作る。CMake パッケージ・pkg-config・C の利用例・Python wheel・クイックスタートを同梱 |
| 検証 | 配布アーカイブを別の場所に展開し、CMake と pkg-config の両方で利用例をビルドした。環境変数なし・`/` から実行して SRT / JSON / テキストを確認 |
| 版 | `0.13.0-phase19`。CMake の `project(VERSION)` を唯一の元にした。共有ライブラリは `libsherpa_embed_asr.so.0`（SOVERSION 0） |

## 1. 会議中の話者自動修正

Phase 17 の再ラベリングは flush の時に 1 回だけで、会議中の表示は直らなかった。

- **方法**: ストリーム時間で `live_relabel_sec`（既定 30 秒）ごとに次を行う（1 秒以上のピースが 6 個以上たまってから）
  - `relabel()` で話者全体を分類し直す
  - 修正後の各話者のプロトタイプを、その話者の 1 秒以上のピースの平均で作り直す（重みは発話時間）
  - 修正で現れた新しい話者のプロトタイプを追加する
- **判定と出力**: 以後の会議中の判定は修正済みのプロトタイプで行う。その都度、そのジョブの final の後に
  `speaker_relabel`（`final: false`、C ABI は `ASR_EVENT_RELABEL` で `text="live"`）を出す
- **ID の扱い**: 履歴には、出力したライブの ID と現在の修正済み ID の両方を持つ
  - 次回の分類での ID 付けは、修正済み ID を基準にする（ID が回ごとに入れ替わらない）
  - イベントの `from` は常に、利用者に出したライブの ID
- **計算量**: クラスタ間の平均連結を、微小クラスタの和ベクトルの内積（Σa·Σb / nanb）で計算するようにした。
  ピース数 n の O(n²) から、微小クラスタ数 m の O(m²) に下がる。数時間の会議でも 30 秒ごとの再計算の負担は小さい

| 長い日本語会議（JVNV 4 話者、17.6 分、139 ターン） | 会議中 DER | 後半 2/3 の DER | 最終修正後 DER |
|------|---:|---:|---:|
| 自動修正なし | 0.544 | 0.561 | 0.249 |
| 20 秒ごと | 0.243 | 0.216 | 0.224 |
| **30 秒ごと（既定）** | **0.241** | **0.207** | **0.222** |
| 60 秒ごと | 0.241 | 0.224 | 0.224 |

- 自動修正なしだと、同性の話者が混ざったプロトタイプが会議の終わりまで引きずられる（後半ほど悪い: 0.561）
- 自動修正ありでは、序盤だけが誤り、以後は最終修正とほぼ同じ精度で表示される
- 短い会議（約 100 秒）は最初の 30 秒を直せないので、効果は小さい（0.444 → 0.427）

**DER 評価の不具合も修正**: `der._best_mapping` は話者の対応を総当たり（(参照話者数+1)^仮説話者数）で探していたため、
長い会議で仮説の話者が 15 人程度になると終わらなかった。参照話者の部分集合に対する動的計画法に置き換えた。
同じ最大値を返す（ランダムな 300 ケースで総当たりと一致）ので、DER は同じ値になる。

## 2. 書き起こしの書き出しと文字ごとの時刻

- **文字ごとの時刻**: final イベントで公開する
  - 対象は `raw_text` のうち句読点・空白を除いた各文字。開始時刻は絶対秒
  - Python は `ev["chars"] = [{"c": "あ", "t": 12.34}, …]`
  - C は `AsrEvent.char_times`（`const double*`）と `char_count`（構造体の末尾に追加したので、古い利用側はそのまま動く）
  - C# は `AsrEventArgs.CharTimes`
- **書き起こしの保持**: `TranscriptStore`（`python/sherpa_embed_asr/transcript.py`）と、ネイティブの `TranscriptNative`（`src/transcript.cpp`）が、
  final と最新の relabel を保持する。各区間の話者は、ライブ ID が同じで時間が最も重なる relabel 区間の修正後 ID にする
  - Python: `engine.transcript.export("srt")` / `.save("meeting.json")`。`reset_diarization()` で消去
  - C: `asr_engine_export(engine, "json"|"srt"|"vtt"|"txt", buf, len)`（必要なバイト数を返す）、`asr_engine_transcript_clear`
  - C#: `AsrEngine.Export("srt")`、`ClearTranscript()`
- **形式**

  | 形式 | 内容 |
  |------|------|
  | JSON | `{"version":1,"speakers":[…],"segments":[{start,end,speaker,speaker_live,text,overlapped,backchannel,chars:[{c,t}]}]}`（1 区間 1 行） |
  | SRT | `[spk_0] 本文` |
  | WebVTT | `<v spk_0>本文` |
  | テキスト | 同じ話者が続く間を 1 段落にした `[HH:MM:SS] spk_0: 本文` |

  時刻は小数 3 桁、字幕のミリ秒は floor(t·1000+0.5)。Python と C++ で同じバイト列になる（試験で確認）

## 3. 配布パッケージ

`SHERPA_ONNX_ROOT=… scripts/pack_distro.sh` で次を作る:

| 中身 | 用途 |
|------|------|
| `lib/libsherpa_embed_asr.so.0.13.0`（+ `.so.0` / `.so`）、同梱の sherpa-onnx C API・onnxruntime | 実行時ライブラリ（RPATH `$ORIGIN`） |
| `include/sherpa_embed_asr/asr_c_api.h` | C99 / C++ のヘッダ |
| `lib/cmake/sherpa_embed_asr/` | `find_package(sherpa_embed_asr 0.13)` で `sherpa_embed_asr::sherpa_embed_asr` を使う |
| `lib/pkgconfig/sherpa-embed-asr.pc` | 展開先に依存しない（`${pcfiledir}` 基準）。rpath つき |
| `examples/c/`（`transcribe.c` と CMakeLists） | WAV → SRT / JSON / テキストの最小例 |
| `python/sherpa_embed_asr_harness-0.13.0-py3-none-any.whl` | Python 参照実装 |
| `QUICKSTART.md`、`csharp/`、`docs/`、`licenses/`、`models/`、`configs/`、マニフェスト（sha256） | |

- **アーカイブ**: `dist/sherpa-embed-asr-<版>-linux-x86_64.tar.gz` と `.sha256`。ファイル順を固定し、所有者情報を入れない
- **Windows**: `scripts/windows/pack_distro.ps1`（MSVC・実機）に加え、Linux から
  `scripts/pack_distro_windows_cross.sh`（MinGW）で
  `sherpa-embed-asr-0.13.0-phase19-windows-x64.zip` を作成可能。Wine で
  `asr_bundle_check.exe` → `bundle: OK` を確認済み。PC 側は VC++ 2015–2022 x64
  再頒布可能パッケージが必要（クロス版は CRT DLL を同梱しない）
- **試験**: `ReleaseArchiveTests`（`python/tests/test_native_abi.py`）
  - チェックサムを確認し、アーカイブを一時フォルダに展開する
  - CMake の `find_package` でビルドし、空の環境・`/` から実行して SRT と文字ごとの時刻を確認する
  - pkg-config でビルドし、テキスト出力を確認する

## 試験

- `python/tests/test_phase19_transcript.py`
  - 各形式の出力が期待どおりの文字列になること（修正後の話者・字幕時刻・JSON）
  - 会議中の自動修正で、隠れていた話者のプロトタイプができること
  - Python と C++ で 4 形式の書き出しが一致すること
- **エンジンの一致試験**（ネイティブ／Python）: 区間ごとの relabel 行（会議中・最終）を含めて一致する。
  日本語会議 2 本でも確認した。0.005 秒単位の表示の丸めで 1 か所だけ差が出るが、ラベルは一致

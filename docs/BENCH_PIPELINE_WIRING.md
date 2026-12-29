# ベンチマーク: ファイル／リアルタイム配線検証

検証日: 2026-11-02（sherpa-embed-asr）

## 経路（現状）

### ファイル

UI / API → `EngineHost.start_file` → `_run_file` →
`ZipformerRealtimePipeline.transcribe_file(..., on_progress=)` →
`SimulateStreamingAsr` push/flush → `partial` / `final` イベント →
`_file_progress` → `state()["file"]`（`partial_text` / `segments` / `text`）→
Web / GUI / Console の途中表示 → 完了時 `job.run`。

`transcribe_file` は一時的に `on_event` を差し替え、`finally` で
`_on_live_event` に戻し、`drain_live_finals()` でライブバッファを空にする
（ファイル結果がライブに混ざらない）。

### リアルタイム

マイク → `EngineHost.start_live` → `prepare_live` → `LiveTranscriber` →
`push_pcm` / `drain_live_finals` → `on_segment` → `live_state` → UI。
停止時 `flush` + `finalize_live_stats`（`emit_partials` をファイル用に復元）。

ライブ中は `emit_partials=False`（キャプチャスレッドの RTF 悪化防止）。
途中テキストはどちらの経路も既定で出さない（ファイル `ASR_BENCH_FILE_PARTIALS=1`、ライブ `ASR_LIVE_PARTIALS=1`）。

### 共有状態

| 項目 | 既定 |
| --- | --- |
| Engine | `EngineHost` 内シングルトン・パイプライン |
| ASR provider | CPU（`SHERPA_ONNX_OPENVINO=1` 時のみ OV） |
| Diarization | OFF（`--diarization` / `ASR_ENABLE_DIARIZATION=1` で ON） |
| DLL | `asr_bench` 起動時 `dll_guard.ensure_native_isolation` |

## 見つかった不備と修正

1. **ライブ異常終了時に `finalize_live_stats` が走らない**  
   キャプチャ例外や mid-run 失敗で `emit_partials` が OFF のまま残り得た。  
   → `LiveTranscriber._run` の `finally` で flush / drain / finalize。  
   → `EngineHost._finish_live` でも finalize を安全網として呼ぶ。

2. **`prepare_live` 二重呼び出し時の `emit_partials` 強制**  
   armed 中の再 prepare でも必ず OFF にするよう整理。

3. **回帰テスト追加**  
   `benchmark/tests/test_pipeline_wiring.py`（on_event 復元・partials・Host file→live）。

## 確認コマンド（抜粋）

```text
C:\py311\python.exe -m pytest benchmark/tests/test_pipeline_wiring.py
  benchmark/tests/test_zipformer_live_after_file.py
  benchmark/tests/test_zipformer_file_partials.py
  benchmark/tests/test_mic_level_and_live_rtf.py -q
```

`ja_synth_5s.wav` の EngineHost ファイル→ライブ スモークで、
ファイル途中テキスト・最終テキスト・ライブ非空・`emit_partials` 復元を確認。

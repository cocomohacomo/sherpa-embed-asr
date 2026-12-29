# エンジンを C++ に一本化する計画（段階的）

いまは同じエンジンを 2 つ持っている。

| | 使っているところ | 規模 |
|---|---|---|
| C++（`src/`、C ABI `asr_c_api.h`） | C#、配布ライブラリ、`asr_events_jsonl` | 約 7,600 行 |
| Python（`sherpa_embed_asr.pipeline` ほか） | ベンチアプリ（4 つのランチャー）、評価コマンド | 約 7,900 行 |

新しい機能は両方に書き、一致テスト（`test_native_abi.py` ほか）で同じ結果を確かめてきた。
製品のエンジンを C++ 1 つにし、Python は研究用の参照実装として残す。

## 段階
1. **（実装済み）** `sherpa_embed_asr.native_engine.NativeStreamingAsr`: C ABI の上に、Python エンジン
   （`SimulateStreamingAsr`）と同じ使い方・同じイベントの層を置く。ベンチアプリは
   `ASR_ENGINE=native` または `--engine native` で C++ エンジンを使う（段階 2 で既定を auto に変更）。
2. **（実装済み）** 目標機で両方を比べ（テスト・DER・ライブ・日本語パス）、ベンチアプリの既定を `auto`
   （C++ ライブラリがあれば native、無ければ python）にした。配布パック（`scripts/windows/pack_distro.ps1`）は
   作成時に C++ エンジンでの書き起こしを確かめる（`benchmark/smoke_engine.py`）。
3. Python エンジンは参照実装として凍結する（新機能は C++ に入れる。一致テストは残す）。
   製品で必要な Python だけの機能は、先に C ABI へ移す。

## 段階 1 の内容
- 設定は同じ `AsrHarnessConfig`（`config_schema.json` の `native` / `struct` で C++ に渡す）。
  C++ に無い設定（いまは `llm_context_reading` だけ。かな読みはこの層で付ける）は無視し、
  既定と違うものは `engine_ready` イベントの `native_ignored` に出す。
- イベントは Python エンジンと同じ形（final / partial / speaker / turn / overlap / speaker_relabel）。
  C++ が区間ごとに出す振り直しは 1 つの `speaker_relabel` にまとめ、確定の `overlap_ranges` も埋める。
- C ABI に追加: `asr_engine_set_options`（変えられるのは途中経過の設定、ストリームの間の `input_mode`、次のストリームから効く `channel_xtc`・`channel_fixed_speakers` だけ。ベンチはライブ録音で
  途中経過を止め、ファイルで戻す）、`asr_engine_stats_json`（ASR・話者分離・句読点の処理時間）。
- Windows: native では、ベンチ起動時の `sherpa_onnx` wheel の onnxruntime の先読み（`dll_guard`）をしない。
  `sherpa_embed_asr.dll` が同じフォルダの sherpa-onnx / onnxruntime を読む（同名 DLL は先に読んだ方が勝つため）。
- ライブラリの場所: `SHERPA_EMBED_ASR_LIB`、無ければインストール先の `bin` / `lib`、開発中は `build/`。
  sherpa-onnx / onnxruntime の DLL は、ライブラリの隣、`SHERPA_EMBED_ASR_DLL_DIRS`、`SHERPA_ONNX_ROOT` の `bin` / `lib`、
  ビルド時の `SHERPA_ONNX_ROOT`（`CMakeCache.txt`）から探す（開発用の `build/Release` に DLL をコピーしなくてよい）。
  読めないときは探した場所を添えた `ModelNotReadyError`。
- テスト: C++ エンジンは pytest のプロセスでは動かさない（`tests/engine_child.py` / 子 pytest）。
  Windows では wheel の onnxruntime と同じプロセスに載せると、目標機でアクセス違反が出たため。

## 確認
- Python エンジンとイベントが一致: 話者分離 ON / OFF、途中経過 ON / OFF、重なりのある 13 人の会議
  （`python/tests/test_native_engine.py`）。
- ベンチアプリのテスト 88 件が `ASR_ENGINE=native` でも通る。

## Python だけだった機能の移植（段階 1 の続き）
| 機能 | C++ での形 | 確認 |
|---|---|---|
| 非同期の確定（`parallel_workers`） | 1 以外なら ASR プール（`parallel_workers` 本、0 = 自動）が待ち行列の発話を先に認識し、確定用ワーカースレッド 1 本が話者付けと出力を発話順に行う（[REFACTOR_REPORT.md](REFACTOR_REPORT.md)、e2e RTF −30%）。`push_pcm` は VAD と途中経過だけで戻り、確定待ちの間は途中経過を飛ばす（Python と同じ）。待ちは 32 発話まで（超えたら `push_pcm` が待つ。捨てない）。`asr_engine_drain` / `asr_engine_pending_sec`、ワーカーの失敗は次の `push_pcm` / `flush` / `drain` が返す（`reset` まで）。確定のイベントはワーカースレッドから届く | 同期と同じイベント（話者分離 ON / OFF）。`push_pcm` の最大待ち 0.46 → 0.07 秒 |
| LLM 連携の出力（`llm_context`） | `ASR_EVENT_LLM_CONTEXT`（JSON）、`asr_engine_llm_session_json`。かな読みはホスト | Python と同じレコード（トークン・確信度・辞書の置換を含む） |
| 途中経過の間隔の伸長（`partial_growth`） | `PushPcm` の判定 | Python と同じ途中経過 |
| 整形 LLM のアイドル停止（`polish.residency` / `idle_unload_sec`） | `PolishRuntime` のワーカー | ビルド・設定の一致 |

削除したもの（Python だけにあり、製品で使わない）: 埋め込みの混ざりによる重なり検出、community-1 バックエンド。

## 時刻の軸（REFACTOR B13、2026-11-13）

| 操作 | イベントの時刻（`t0_sec` など） | 話者・書き出し |
|---|---|---|
| `flush` / `reset` | **続く**（次のストリームは前のストリームの終わり、または経過した実時間の遅い方から） | 話者・書き出しは残る（同じ会議） |
| `reset_diarization`（ストリームの合間に呼ぶ） | 次のストリームが **0 から**（新しい会議） | 話者・書き出しを消す |

- イベントの時刻・文字ごとの時刻・`llm_context` の時刻・書き出し（`asr_engine_export`）は 1 本の軸に乗る。ホストが渡す時刻
  （`label_speaker`・`reject_speaker`・`unlabel_speaker`・`move_segment`・`edit_final`）も同じ軸なので、前のストリームの確定も指定できる。
- `t0_unix` は従来どおり実時刻で、新しい会議でも戻らない。`stats_json` の `stream_offset_sec` は今のストリームの始まり
  （ストリームごとの録音の位置に直すときに引く）。
- `continuous_time=0` で従来の動作（ストリームごとに 0 から）。Python の `NativeStreamingAsr` は Python 参照実装と同じこちらが既定
  （評価ツールとベンチの再生がストリームごとの時刻を前提にしている。`continuous_time=True` で切り替え）。
- `reset_diarization` をストリームの途中で呼んだときは、そのストリームの残りと重ならないよう時刻は続ける。

## 未対応（段階 2 以降）

## Python 参照実装の位置づけ（REFACTOR E1、2026-11-09）

- 製品は C++（C ABI / C#）。Python の `SimulateStreamingAsr` は**計測・評価用の参照実装**。
- 新しい機能は C++ にだけ入れる（例: ASR プールの統計、ユニークタイムスタンプ `t0_unix`、FinalizeQueue）。
  Python へ移植するのは、評価スクリプトが Python 側の挙動を必要とする場合だけ。
- 既存機能の一致テスト（`test_native_abi`・`test_native_text_parity`・`test_vad_limit` など）は維持する。
  比較は同じ条件（`parallel_workers=1` 等）で行う。ORT のスレッド数が違うと僅差の認識結果が入れ替わりうるため。
- 設定は `config_schema.json` が唯一の出典。C++ の単純なオプションは `scripts/gen_option_table.py` で生成する。


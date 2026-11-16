# リファクタ計画 — main（e79bf37）コードレビュー結果

対象: `main` @ e79bf37（Phase 25 プラン追加時点）。観点はバグ、エラーリスク、メンテナンス性。
中心はネイティブ製品パス（`src/` と `include/`、C ABI、C# バインディング）。Python は参照実装・計測用として、関係する箇所だけ見た。

確度の表記:
- **確認済** — 実行して再現した
- **コード上確定** — 読めば成立するが、再現テストはまだ無い
- **要確認** — 依存ライブラリの挙動などで成否が変わる

---

## 0. 結論（要約）

1. **main の CI が赤い。** 現在の smoke と nightly は失敗している。smoke の原因は `test_config_parity` の 12 件（ローカルで再現）。Phase 24 で既定値を schema 側へ移したのに、`configs/asr_diarization*.json` に同じ値が残っている。
2. **既定設定で話者分離をオンにすると、データ競合が起きる。** 既定値は `parallel_workers=3`、`turn_commit=true`、`embed_cache=true`。この組み合わせで、push スレッドと final ワーカーが `OnlineSpeakerClusterer` の埋め込みキャッシュ（`std::map`）を同時に変更する。クラッシュしうる未定義動作。最優先で直す。
3. **Reset / Flush 後に埋め込みキャッシュが古い音声の値を返す。** キーは絶対サンプル位置だが、Reset でその位置が 0 に戻る。キャッシュは消えない。
4. **LLM ポリッシュが ASR を最大 120 秒止める。** これは「ASR をブロックしない」という契約に反する。さらにエラーが捨てられ、失敗が成功として通知される。
5. メンテナンス性の主因は 3 つ。`Engine` が 1,600 行の神クラスであること。スレッドの所有関係が暗黙であること。オプション定義を 4〜5 か所で手作業で同期していること。Phase 25 で `EmitFinal` に段を足す前に、ここを分割しておくのが安全。

## 実施結果（R0 / R1、2026-11-09）

R0 と R1 を実施した。R2 以降（`Engine` の分割など）は挙動不変の保守性改善なので、下の「次のリファクタ候補」で順番を組み直した。

### 検証（同じマシンで、リファクタ前の `main` e79bf37 のビルドと比較）

| 項目 | リファクタ前 | リファクタ後 |
|---|---|---|
| smoke（Python 単体テスト） | 12 件失敗 | 全件成功（`python/tests` 276 件、実モデル込み） |
| `benchmark/tests` | 2 件失敗（テスト順依存・古い文言） | 132 件成功 |
| TSan（話者分離 on・`parallel_workers=3`、詰めた会話 6 分） | **データ競合 70 件**（埋め込みキャッシュ） | **0 件** |
| flush 後の 2 本目でのキャッシュヒット（新規エンジンでは 0） | 1（前の録音の埋め込みを流用） | 0 |
| 不正な数値オプション `vad_threshold=abc` | 黙って 0（VAD が全区間を音声扱い） | 既定 0.35 を保持し警告 |
| 会議 DER_w（JVNV 6 本、isolated / continued） | 0.0954 / 0.0520 | 0.0954 / 0.0520（完全一致） |
| e2e RTF_w（2 回平均、isolated / continued） | 0.039 / 0.043 | 0.039 / 0.037（差は計測揺れの範囲） |
| ReazonSpeech 200 発話 CER（雑音なし / SNR 10） | 13.98% / 17.10% | 13.98% / 17.10%（完全一致） |

精度と速度は変わらない（挙動を変えない修正なので狙いどおり）。向上したのは、未定義動作の除去、
ライブセッションの正しさ、ホストへのエラー通知、CI で競合を検出できるようになったこと。

### 実施内容

| ID | 対応 |
|---|---|
| B5 / R0 | 既定値と重複する設定キーを削除し CI を緑に。警告ゼロ（`campplus_trunk.cpp` の無視していた `OrtStatus` も処理） |
| B1 | `EmbedCache` クラス（mutex + atomic カウンタ）に分離。統計は話者分離器から直接読む |
| B2 | `Engine::Reset` でキャッシュを消去 |
| B3 / B4 | ポリッシュのサーバ起動ロックをキューのロックから分離。失敗は `ASR_EVENT_ERROR`、POLISHED の `raw_text` に入力。遅延生成をロック |
| B6 / B7 / B8 | 全 C ABI を例外ガード。`last_error` をスレッド安全に。コールバック内からの変更系 API を拒否 |
| B9 | `asr_engine_is_ready` / `asr_engine_init_warnings` / `asr_event_struct_size` を追加。C# と Python が使う |
| B10 | `CreateProcessW`（日本語パス）、応答 JSON を `json_lite` で解析（`\uXXXX`）、WSA の対応 |
| B11 | 数値オプションを C ロケールで厳密に解析 |
| B12 | `RunAsr` の null チェック |
| CI | nightly に TSan ジョブ（上の 70 → 0 を検出できる入力を CI 内で生成） |
| ENGINE.md | C# に `SetOptions` / `StatsJson` |
| テスト | `python/tests/test_refactor_r1.py`、`benchmark/tests/conftest.py`（環境変数の復元） |

B13（Reset 後のタイムライン仕様）と B14（trunk のスレッド安全性）は 2026-11-13 に推奨方式で実施した: B13 は Reset で時刻を続け、新しい会議は `reset_diarization` だけが始める（`continuous_time`、[ENGINE.md](ENGINE.md)「時刻の軸」）。B14 は共有トランクを 4 スレッドから同時に呼ぶストレスを TSan で確認し nightly に追加（[REFACTOR_REPORT.md](REFACTOR_REPORT.md) 5 巡目）。

---

## 1. バグ・エラーリスク

### P0 — すぐ直す

| ID | 内容 | 場所 | 確度 |
|---|---|---|---|
| B1 | **話者分離器へのデータ競合。** `MaybeTurnCommit` は push スレッドから `WorkLock` を取らずに `diarizer_->FindTurnCut` を呼ぶ。`FindTurnCut` は const だが `mutable embed_cache_`（`std::map`）を Prune・挿入し、カウンタも更新する。同じ時間にワーカーは `FinalizeAudio` → `LabelSegment` → `EmbedCached` で同じ map を変更する。どちらも `stats_.embed_*` / `seg_*` へロック無しで書く。既定の async 設定（`parallel_workers=3`）で話者分離を有効にすると、必ずこの経路を通る。 | `src/engine.cpp:1132-1157`, `:1261`, `:801-807` / `src/diarization.cpp:338-357`, `:392` | コード上確定 |
| B2 | **Reset 後に古い埋め込みがキャッシュから返る。** キャッシュキーは `{abs_start, n}`。`Engine::Reset()`（`Flush()` からも呼ばれる）は `vad_fed` とリングを 0 に戻すが、キャッシュを消すのは `ResetDiarization()` だけ。`PruneEmbedCache(origin)` は origin より前を消すだけなので、時刻が巻き戻ると古いエントリが残る。2 本目のファイルや、flush 後のライブ再開で、別音声の埋め込みがキャッシュヒットする。（訂正: Python 参照実装にはキャッシュ実装が無く、ネイティブだけの問題。） | `src/engine.cpp:1605-1640` / `src/diarization.cpp:300-314`, `:329-336` | コード上確定 |
| B3 | **ポリッシュの起動待ちが ASR を止める。** `PolishRuntime::WorkerMain` は `mu_` を保持したまま `EnsureServerLocked` → `WaitServerReady` を呼び、最大 120 秒待つ。その間、`EmitFinal` → `RequestPolish` → `Enqueue` が同じ `mu_` を待つ。`Enqueue` は final ワーカーまたは push スレッドから呼ばれるので、そこで止まる。Windows のみ。 | `src/polish.cpp:381-388`, `:431-455` / `src/engine.cpp:745` | コード上確定 |
| B4 | **ポリッシュのエラーが失われる。** `EmitPolished` の `error.empty() ? text : text` で error を捨てている。失敗すると原文がそのまま `ASR_EVENT_POLISHED` として通知され、ホストは成功と区別できない。さらに `RequestPolish` の `polish_` 遅延生成は、ホストスレッド（`asr_polish_request`）とワーカー（`EmitFinal`）の両方から同期なしで走る（`unique_ptr` の競合）。 | `src/engine.cpp:391-429` | コード上確定 |
| B5 | **main の CI が赤い。** `test_config_parity.test_config_files_state_only_overrides` が 12 件失敗する。`asr_diarization.json` / `asr_diarization_der.json` に、既定値と同じ `parallel_workers=3`、`asr_unit=segment`、`diarization.embed_backend=trunk`、`trunk_share`、`turn_commit_interval_sec=0.5`、`asr_parallel`、`embed_cache` が書かれている。 | `configs/asr_diarization*.json` | 確認済 |

### P1 — リファクタ着手前に直す

| ID | 内容 | 場所 | 確度 |
|---|---|---|---|
| B6 | **C ABI の例外境界に穴がある。** 次の関数は `Guarded` で包まれていない: `asr_engine_stats_json`、`llm_session_json`、`voiceprint_profiles`、`pending_sec`、`rtf`、`segment_count`、`speaker_count`、`provider_used`、`destroy`。`bad_alloc` や `std::system_error`（mutex）が C ABI を越えると、ホストプロセスが terminate する。 | `src/c_api.cpp:630-704`, `:789-793` | コード上確定 |
| B7 | **`last_error_` の競合と寿命。** `Guarded` / `SetLastError` は任意のホストスレッドから `std::string` を書き換える。`LastError()` はその `c_str()` を返すので、別スレッドの書き込みでポインタが無効になる。 | `include/sherpa_embed_asr/engine.hpp:118-120` | コード上確定 |
| B8 | **コールバック内からの再入でデッドロック・UAF が起きる。** `Emit` は非再帰の `emit_mu_` を持ったままホストのコールバックを呼ぶ。そのため、コールバック内で `set_callback` / `relabel` / `label_speaker` / `flush` を呼ぶとデッドロックする。ワーカースレッド上で `FinalizeSpan` を呼ぶと、back-pressure 待ち（`inflight_ < 32`）で自分自身を待つ。コールバック内の `destroy` では `StopWorker` が detach し、その後に解放済みメモリを使う。 | `src/engine.cpp:191-204`, `:964-970`, `:1016-1018` | コード上確定 |
| B9 | **初期化失敗がホストから見えない。** `asr_engine_create_ex` は Init に失敗しても非 null を返す（設計どおり）。C# の `AsrEngine` コンストラクタは null しか検査しないので、壊れたエンジンが黙って作られる。さらに `engine_ready` METRICS（警告を `raw_text` に載せる）は Init 内、つまり `set_callback` より前に発火するので、誰も受け取れない。 | `src/engine.cpp:378-386` / `csharp/SherpaEmbedAsr/AsrEngine.cs:25-36` | コード上確定 |
| B10 | **Windows で日本語パスが通らない。** `CreateProcessA` に UTF-8 パスをそのまま渡している。ユーザー名が日本語だと llama-server を起動できない。応答 JSON の自前パーサは `\uXXXX` を解釈しない（`u3042` のように文字化けする）。 | `src/polish.cpp:445`, `:139-176` | コード上確定 |
| B11 | **オプション値の解析が緩い。** `atof` を使っているため、不正な値は黙って 0 になり、ロケール依存でもある。範囲チェックが無い（例: `vad_threshold=abc` → 0）。`parallel_workers` は「1 以外ならすべて async」で、`0` も async になる。 | `src/engine_options.cpp:50` 以降 | コード上確定 |
| B12 | `RunAsr` が `SherpaOnnxCreateOfflineStream*` と `GetOfflineStreamResult` の null を検査していない。 | `src/engine.cpp:491-497` | コード上確定 |
| B13 | **Reset でタイムラインが 0 に戻るが、話者履歴と transcript は残る。** flush を挟んだ連続セッションでは、`history_` / transcript の時刻が重なる。その結果、`label_speaker(t0,t1)` やエクスポートが 2 本分の区間にヒットする。仕様なのか不具合なのかを決める必要がある。 | `src/engine.cpp:1605` | 要確認（仕様判断） |
| B14 | sherpa の `OfflineRecognizer` と埋め込み抽出器を複数スレッドから並行に呼んでいる（`diar_asr_parallel` の ASR スレッド + LabelSegment）。ORT の `Run` はスレッドセーフだが、trunk 自作パス（`campplus_trunk.cpp`）がスレッドセーフかは未確認。 | `src/engine.cpp:785-796` | 要確認 |

### P2 — 衛生面

- 公開ヘッダ `asr_c_api.h:164` のコメント内に `configs/*.json` がある。`-Wcomment` 警告が利用側のビルドにも出る。
- 未使用関数の警告: `ShortTextLength`、`JsonEscape`、`ExtractJsonStringField`、`L2NormalizeLocal`。
- `asr_c_api.h:84` のコメントが「openvino DEFAULT」と書いているが、実際の既定は cpu。`SHERPA_EMBED_ASR_VERSION_STRING` の fallback が `0.13.0-phase19` のまま古い。
- `Impl` の commit カウンタ（`early_commits` ほか）と `partial_clock` が `Reset()` で戻らない（手書きの Reset 一覧に漏れている）。
- Windows の `PickEphemeralPort` が毎回 `WSAStartup` し、`WSACleanup` していない。ポートは「bind → close → 使用」の手順なので TOCTOU がある。

---

## 2. メンテナンス性

| ID | 問題 | 影響 |
|---|---|---|
| M1 | **`Engine` が神クラス**（`engine.cpp` 1,642 行）。VAD とリング、4 種の commit 方針（early / turn / sentence / VAD 強制カット）、final 生成（ASR、話者分離、分割、retract）、イベント組み立て、async ワーカー、voiceprint 中継、transcript が 1 クラスにある。`Impl` は約 40 個の状態フィールドを持ち、Reset が手書き。 | Phase 25 の段追加で `EmitFinal` がさらに肥大化する。Reset 漏れ（P2）の温床。 |
| M2 | **スレッドの所有関係が暗黙。** `recursive_mutex WorkLock` + `try_lock` スナップショット + `q_mu_` + `emit_mu_` + `stats_mu_`。どのデータをどのスレッドが持つかがどこにも書かれていない。const メソッドが `mutable` キャッシュを変更していて、変更が型に表れない。 | B1・B4・B7 の根本原因。 |
| M3 | **オプション定義が多重管理。** `config_schema.json`、`EngineOptionsNative` の構造体、`ParseOptions` の約 100 分岐の if 連鎖、`DumpOptions`、Python `pipeline/config.py`、C# 側。 | キーを 1 つ足すたびに 5〜6 か所を同時に直す必要がある。B5 もここから出た。 |
| M4 | **Python 参照実装と C++ の二重実装。** parity テストで同期を担保している。 | 挙動を変えるたびに 2 回実装することになる。B2 のように両方が同じバグを持つと、テストで検出できない。 |
| M5 | **マジックナンバーの散在。** 0.25 s の再試行間隔、キュー 32、最小 0.3 s、early commit の下端 2.0 s、平滑化 0.12、+0.10 s、4 文字など。 | チューニング箇所が見えない。 |
| M6 | **`diarization.cpp`（1,601 行）の責務混在。** オンラインクラスタリング、relabel（約 350 行の関数）、turn cut、セグメンテーション、埋め込みキャッシュ。 | B1 の修正が局所化できない。 |
| M7 | **ABI 構造体を末尾追記で拡張しているが、サイズ／版の検出手段が無い。** C# 側の `AsrEventNative` は手書きのミラー。 | ホストとの不一致が実行時まで分からない（`test_native_abi.py` で一部カバー）。 |
| M8 | **コード内コメントに Phase 番号の履歴が多い**（「Phase 21 P3」など）。設計ドキュメントは Phase ごとに 25 本ある。 | 現在の設計を 1 か所で読めない。 |
| M9 | **CI にサニタイザが無い。** smoke は sherpa 無しの ABI シェルしかビルドしない。 | データ競合や UAF が CI で見つからない。 |

---

## 3. リファクタ計画

方針: **挙動を固定してから分割する。** 各ステップは独立にマージできる小さな差分にし、ゲートを満たしてから次へ進む。
Phase 25 との関係: R0〜R1 は Phase 25α より前に行う。R2 は 25β（`EmitFinal` への段追加）より前に完了させる。

### R0 — 足場（0.5〜1 日）

1. **B5 を修正**: 既定値と重複するキーを `configs/asr_diarization*.json` から削除し、smoke を緑にする。
2. P2 の警告をゼロにする。nightly に `-Werror`（GCC、sherpa ありビルド）を追加する。
3. **特性テスト（ゴールデン）を取る**: `asr_events_jsonl` で `testdata/fixtures/{sample_16k, ja_meeting_synth_16k, multi_spk_synth_16k}.wav` を処理する。組み合わせは {sync=`parallel_workers=1`, async=3} × {話者分離 off/on}。イベント列（時刻は 1 ms に丸める）を nightly で比較する。
4. **nightly に TSan ジョブを追加**: 話者分離 on、async の組み合わせで `asr_events_jsonl` と `embed_cache_smoke` を回す。現状は B1 で失敗するはずで、それが正しい。

ゲート: smoke 緑。ゴールデンを保存済み。TSan が B1 を検出することを確認済み。

### R1 — バグ修正（小さな差分、各々にテストを付ける）

| 順 | 対象 | 修正方針 |
|---|---|---|
| 1 | B1 | 当面は `diarizer_` へのアクセスをすべて専用 mutex（`diar_mu_`）で直列化する。`MaybeTurnCommit`、`FinalizeAudio`、voiceprint 系、`DiarizationSpeakerCount` が対象。`stats_` の embed / seg カウンタは diarizer から読むだけにして二重書きを無くす。push スレッドが final の話者分離を待つ時間は RTF と partial 遅延で計測する。 |
| 2 | B2 | `Engine::Reset()` で `diarizer_->ClearEmbedCache()` を呼ぶ（Python 側も同様）。キャッシュキーに世代番号を足すのが安全側。Reset → 同じ音声の再投入で、キャッシュヒットが 0 になるテストを付ける。 |
| 3 | B3/B4 | `WorkerMain` で `EnsureServer` の間は `mu_` を手放す（サーバ状態は専用 mutex に分ける）。`Enqueue` はロックを短時間しか取らないようにする。`EmitPolished` に error を載せる（`ASR_EVENT_ERROR` を併発するか、`raw_text` に error を入れる。仕様は 1 つに決める）。`polish_` の生成は `std::call_once` か Init 時のみにする。 |
| 4 | B6/B7 | ABI 関数をすべて `Guarded` で包む。`last_error_` は mutex で守り、`LastError()` は thread_local のコピーを返す（ポインタは次の呼び出しまで有効、と明記する）。 |
| 5 | B8 | コールバック内からの API 呼び出しを検知して `-1` を返す（thread id か「emit 中」フラグ）。ヘッダに禁止事項として明記する。`destroy` はワーカースレッド上では拒否する。 |
| 6 | B9 | `asr_engine_is_ready()` と `asr_engine_init_warnings()` を追加する（ABI に追記するだけ）。C# のコンストラクタは未初期化なら例外を投げる。 |
| 7 | B10/B11/B12 | `CreateProcessW` + UTF-8→UTF-16 変換を使う。JSON は既存の `json_lite.hpp` で解析する。数値は `strtod` + 終端チェック + C ロケールで読み、範囲外は警告して既定値を使う。`RunAsr` に null チェックを入れる。 |
| 8 | B13/B14 | 仕様を決める（推奨: Reset は時刻を継続し、新しい会議は `reset_diarization` だけが始める）。trunk のスレッドセーフ性は TSan で確認する。 |

ゲート: TSan クリーン。ゴールデンは意図した差分（B2）以外は一致。目標機の RTF が R0 比 +3% 以内。

### R2 — `Engine` の分割（挙動不変）

現在の `Engine` を責務ごとに抽出し、`Engine` は C ABI 向けの façade にする。

```
Engine (façade: ABI 状態, last_error, callback 登録)
 ├─ StreamSegmenter   VAD + PcmRing + commit 方針 (early/turn/sentence/VAD cut)
 │                     → 出力は FinalJob (audio, t0, speech span, cut_end) だけ
 ├─ FinalizeQueue      sync / async (worker, back-pressure, sticky error)
 ├─ Finalizer          ASR + 話者分離 + 分割 + retract → イベント値の列を返す（emit しない）
 ├─ EventSink          emit_mu_, 文字列の寿命管理, 再入ガード, transcript への記録
 └─ PartialDecoder     partial のペース配分 (interval/duty/growth/clock)
```

- `Impl` の状態をサブ構造体へ移し、各サブ構造体が自分の `Reset()` を持つ（P2 の Reset 漏れを構造で防ぐ）。
- `StreamSegmenter` は VAD 判定を注入できる形にする。モデル無しで commit 方針の単体テスト（C++）が書けるようになる。
- マジックナンバー（M5）は各コンポーネント冒頭の名前付き定数に移す。
- 手順: ① `EventSink` → ② `FinalizeQueue` → ③ `Finalizer` → ④ `StreamSegmenter`。1 段ごとに PR を分け、毎回ゴールデン一致を確認する。

ゲート: ゴールデンが完全一致。RTF ±3%。`engine.cpp` が 600 行以下。

### R3 — スレッド所有の明確化

- 話者分離器（と埋め込みキャッシュ）は **Finalizer スレッドだけ** が所有する。`FindTurnCut` は push スレッドから「turn cut 要求」としてキューに積むか、cut 判定をワーカー側に移す。`diar_mu_` を外せるか評価する。
- `recursive_mutex` / `try_lock` スナップショットを廃止し、統計は `PublishStats` した値だけを読む（atomic か seqlock）。
- 各クラスのヘッダに「所有スレッド」を書く。const メソッドで `mutable` を変更しない（`EmbedCache` をクラスとして分離し、独自の mutex を持たせる）。

ゲート: TSan クリーン（async 3 / sync）。push 呼び出しの p99 レイテンシが R2 比で悪化しない。

### R4 — オプションの単一ソース化

- `config_schema.json` から生成した `.inc`（既存の `config_schema_data.inc.in` を拡張）にフィールドポインタ、型、範囲を X-macro で並べる。`ParseOptions`、`DumpOptions`、検証、`SetRuntimeOptions` の許可リスト（`runtime: true` フラグ）をすべてこの表から作る。
- Python・C# 側の対応表も同じ schema からテストで照合する（既存の `test_config_parity` を拡張）。

ゲート: `ParseOptions` の分岐がゼロ。`asr_options_dump` の出力が R3 と一致。

### R5 — `diarization.cpp` の分割と ABI 衛生

- `OnlineClusterer`、`SessionRelabeler`（relabel、live relabel、`ApplyRelabel`）、`TurnCutDetector`、`EmbedCache` に分ける。約 350 行の relabel 関数は段階ごとの関数にする。
- ABI: `asr_abi_event_size()` を追加し、C# 側で `Marshal.SizeOf<AsrEventNative>()` と起動時に照合する。
- Phase 番号の履歴コメントを整理し、`docs/ENGINE.md` に現行アーキテクチャ（上の図、スレッド所有、イベント順序）を 1 本にまとめる。

### やらないこと（このリファクタでは）

- 認識精度・RTF のチューニング（ゴールデンが崩れるため。Phase 25 側で行う）。
- `benchmark/` の GUI アプリ（`gui.py`、`page.py`、`engine.py` 各 1,000 行超）の整理。製品パス外なので別計画にする。
- Python 参照実装の廃止判断。R1 の B2 を両側に入れたうえで、R4 後に改めて決める。

---

## 4. 着手順（推奨）

1. R0-1（CI を緑にする。数行）
2. R0-3/4（ゴールデンと TSan）
3. R1-1（B1）、R1-2（B2）
4. R1-3（ポリッシュ）、R1-4〜6（ABI）
5. R2（`EventSink` から順に）
6. Phase 25α に着手。R3〜R5 は Phase 25 と並行して進める。

---

## 5. 次のリファクタ候補（Cursor 執筆の Phase ドキュメントの残課題を統合）

> 1〜3・5 と R2〜R5 は実施済み。改善・悪化の判定は [REFACTOR_REPORT.md](REFACTOR_REPORT.md)。
> 4 は 2026-11-13 に再測定した: meet00 の差は再現するが、会議全体ではトランクと単体 CAM++ のどちらも一貫して良くはならず RTF も同じなので既定は変えない。6 は未着手（同性話者の統合、meet02 の DER 0.29 の原因。REFACTOR_REPORT 4 巡目）。

R0 / R1 の後、残りを次の順で進める。Phase 21〜25 の「残課題」「次段」と `ENGINE.md` の「未対応」を出典として併記する。

| 順 | 候補 | 種別 | 出典 | 理由 |
|---|---|---|---|---|
| 1 | **R2: `EventSink` / `Finalizer` 分離** | 保守性 | 本書 R2、PHASE25 §5 | Phase 25α の `correction_suggest` は `EmitFinal` に段を足す。先に分けないと 1 関数がさらに肥大化する |
| 2 | **C++ の確定プール（複数ワーカー）** | 速度 | PHASE24 残課題、ENGINE.md 未対応 | C++ の確定ワーカーは 1 本。Python の `parallel_workers` > 1 相当で e2e RTF をさらに下げられる。R3（話者分離器の所有スレッド明確化）が前提 |
|  | → 2026-11-16 確認: 実装済み（`FinalizeQueue` の ASR プール `parallel_workers`、既定 3。話者付けと出力は発話順に 1 本）。ファイル処理で最初の途中表示は 0.11 秒・最初の確定は 0.24 秒（2 コアに制限して 0.45 / 0.71 秒、290 秒の会議・話者分離あり）。待ちはエンジンの外（送信・表示の間隔）にある | | | |
| 3 | **R3: 話者分離器のスレッド所有** | 正しさ | 本書 R3 | 2 の前提。現在は `EmbedCache` のロックで安全だが、FindTurnCut を確定側へ移すと push スレッドがさらに軽くなる |
| 4 | **trunk share の meet00 DER を host 並みに** | 精度 | PHASE24 残課題、PHASE21 次段 | 境界クロップ（cos≈0.97）の影響。trunk 既定化で時間加重 DER が +0.020 |
| 5 | **R4: オプション表の単一ソース化** | 保守性 | 本書 R4 | 今回 `ParseNumber` で厳密化したが、分岐の連鎖は残っている |
| 6 | flush 時 ERes2NetV2 | 精度 | PHASE22/23 残課題、PHASE21 P6 | 履歴に PCM が無く大きい変更。2〜4 の後 |
| 7 | ASR 経路の改善（cpCER・声紋登録・ホットワード反映・確定ワーカー複数化） | 精度・速度 | 本依頼 | [ASR_PATH_PLAN.md](ASR_PATH_PLAN.md)。デノイズ前処理と SenseVoice 換装は評価の結果除外 |

見送り（出典どおり）: CAM++ INT8 埋め込み（PHASE21: 速度・DER とも不通過）。


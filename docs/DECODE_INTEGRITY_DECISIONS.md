# 音声欠損対策の監査結果: 採用・不採用の判断記録

対象: 2026-12-06 の静的監査（WAV/FLAC/CAF/MP3/Ogg/Media Foundation、PCM リング、Queue→SessionAudio→WAV）。
実装済み: `cbf5d2a`, `6262f4d`。
2026-12-07 に不採用理由を現行 main のコードと照合し、**実装候補から除外できる案** と **継続課題** を分離した。

## 採用したもの（参照用）

| 項目 | コミット | 内容 |
|---|---|---|
| WAV 切断 | cbf5d2a / 6262f4d | RIFF data chunk の宣言長 > 実サイズを拒否（0 / 0xFFFFFFFF は長さ不明として許容）。uninit 前に container 保存、桁あふれしない境界判定、ch=0 を明示エラー |
| FLAC 切断 | cbf5d2a | STREAMINFO のフレーム数（0 = 不明は除外）より少なければ拒否 |
| CAF | 6262f4d | 宣言長が残量超過 → 拒否（-1 = 末尾まで は許容）。フレーム途中で終わるデータ → 拒否 |
| Media Foundation | 6262f4d | Convert / Lock / Unlock 失敗・フレーム端数 → 全体失敗。ENDOFSTREAM と同時のサンプルを保持 |
| Ring | cbf5d2a / 6262f4d | Early / Turn / Sentence commit は `Holds()` で全区間保持時のみ実行。Partial の文字時刻の原点を実開始位置に |
| 回帰テスト | 6262f4d | `python/tests/test_decode_truncation.py`（WAV・CAF の正常 / 切断 / 長さ不明） |

## 実装候補リストから除外した案（根拠を確認）

### 1. MP3 の一律な終端完全性判定 — 除外

- MP3 には総フレーム数の必須宣言がない。Xing/Info/VBRI は任意であり、CBR を含め全ファイル共通の期待フレーム数を比較できない。
- dr_mp3 の読み取り API はデコード可能な PCM を返すが、デコード終了だけから「正常 EOS」と「末尾の不完全フレーム・タグ・同期回復」を確実に区別できない。
- したがって、全 MP3 に対する厳格な終端判定を追加すると、正常ファイルを誤棄却する危険があり、現時点では改善が保証されない。
- 再検討条件: 実ファイル fixture を用意し、Xing/Info/VBRI など信頼できるフレーム数情報が存在するファイルだけを対象に、任意の照合として検証する。これは今回の一律判定案とは別の限定機能とする。

### 2. Ogg Vorbis の独自ページパーサ追加 — 除外

- 現行の stb_vorbis API だけでは CRC / sequence / EOS の完全性を外側から確実に判定できず、正確な検査には Ogg ページ層の追加パーサが必要になる。
- デコーダ内部と同じ層を独自実装すると二重実装となり、チェーンストリーム等の正当な形式を誤棄却するリスクも増える。
- したがって、実ファイルによる stb_vorbis の挙動調査と判定仕様がない状態での独自ページパーサ追加は、今回の実装候補から除外する。
- 追記（2026-12-24）: chained stream は 2 本目以降が黙って落ちていたため、ページ長をたどって継ぎ目だけを探し、1 本ずつ従来のデコードと終端検査にかける（完全性の判定は増やしていない）。
- 再検討条件: 正常 / 切断 / CRC 破損 / sequence 欠落 / chained stream の fixture を用意し、ライブラリの実挙動と許容仕様を先に確定する。

### 3. Ring API 全利用箇所の Exact / Clipped 一括置換 — 除外

- 現行の位置オフセットを使う Early / Turn / Sentence commit は `Holds()` の後に `Slice()` する。Partial は clipped view の実開始位置を文字時刻原点へ渡す。RescueGap はリング範囲へ clamp した区間を読む。
- したがって、API 名を一括変更するだけでは、現在のデータ欠損挙動は改善しない。全呼び出し箇所の置換は今回の修正対象から外す。
- 継続ルール: 新しい位置依存処理には `Holds()` を必須とする。clipped read を許す処理は、VAD の固定長窓、Partial の時刻原点補正など、許容する理由と欠損時の意味を呼び出し側に明記する。
- 注意: この判断は VAD の 0 埋めや FinalizeSpan の切り詰めが安全だという意味ではない。それらの動作上の課題は下記に残す。

### 4. Queue / SessionAudio / WAV の全段フレーム数を単純一致させる案 — 除外

- `FinalJob::audio` は認識用の pad / overlap を含むため、入力サンプル数や SessionAudio の保存サンプル数と 1:1 ではない。全段の単純な同値比較は正しい不変条件にならない。
- SessionAudio は PushPcm / PushChannels の入力を別経路で Append し、`Seconds()` は Span payload の合計時間を返す。WAV は session time axis に Span を配置し、Span 間は意図した無音として生成する。このため WAV の総フレーム数と入力フレーム数も常に一致しない。
- よって「全段のカウンタを同じ値にする」案は除外する。
- ただし、各段の損失・重複・意図的無音を区別する監査台帳まで不要という結論ではない。必要性と不変条件を定義する設計課題として継続する（下記）。

## 継続課題（実装・検証リストに残す）

### 1. VAD 窓の 0 埋め — 要修正・再現テスト

- Claude 側の根拠「範囲不足は構造上起きない」は、現行コードからは成立しない。
- `PcmRingNative::Append()` は `buf_.size() > 2 * cap_` になると古い領域を削除して `start_` を進める。一方、`PushChannel()` は入力チャンク全体を Append した後で VAD の `while (vad_fed + kVadWindow <= end)` を回す。入力チャンク長に対する上限検査は `PushPcm()` にない。
- したがって、1 回の大きな Push や VAD 消費遅延で `vad_fed < ring.Start()` となり得る。その場合 `View()` の `got` が 512 未満となり、現行コードは残りを 0 埋めして VAD に渡す。これは実音声を無音に置き換えるため、音声欠損を隠す可能性がある。
- 対応: 大きな単発 Push と遅延相当条件を再現するテストを追加し、(a) chunk 単位で VAD 消費と Append を交互に行う、(b) 欠損窓を明示エラーにする、などの方針を比較する。0 埋めを安全とみなして候補から削除しない。
- **対応済み（2026-12-07）**: 方針 (a) を採用。`PushChannel()` は大きな Push を `min(1 s, Capacity()/2)`（下限 512）ずつ Append→VAD 消費の順に処理する。Append 時の切り詰めは `2*Capacity()` 超過で `Capacity()` まで、piece ≤ Capacity()/2 なので未読音声は常に保持され、VAD が piece を読む時点で直前 `Capacity()-piece` 以上の履歴（= 最長発話 + 2*pad + 1 s 以上）も保持される。つまり 1 s 単位のライブ Push と同じ保証で、FinalizeSpan / Partial / Early commit / 強制カット跨ぎの範囲も保たれる。`SetCapacity()` の下限は 2 窓（1024）。0 埋め経路自体は防御として残す（到達しない）。
- 回帰テスト `python/tests/test_large_push.py`: 全体一括（> 2*Capacity()）、Capacity() 相当×2、2*Capacity() 相当、30 s の履歴保持後の一括、発話途中かつ 1 s 格子外からの一括 — いずれも同じ格子の 1 s ライブ Push と final の本文・区間時刻が完全一致。修正を外すと 5 件すべて失敗することを確認。
- 追加強化（同日、外部レビュー反映）: Push / Flush / Reset の戻り値を検証、final は句読点込みの本文と丸めない区間時刻で完全一致（正規化本文も別途比較）、最終 final が 70 s 超（80 s 終端付近まで処理）、`audio_sec` ≈ 80、Reset 後の一括 Push（時刻は壁時計で連続するため差分一定で比較）を追加。0 埋め経路は stats_json `vad_zero_padded` で監査し、全ケース 0 を検証。
- 実行環境: Linux x86_64 コンテナ、sherpa-onnx 同梱ビルド、Zipformer ja reazonspeech、`.cache/eval/ja_meet_tight/meet04.wav` 先頭 80 s。コマンド: `cd python && python3 -m pytest -q -p no:cacheprovider tests/test_large_push.py`。結果: 修正後 全件 PASS（約 2.5 分）／修正前（分割なし）5 件中 5 件 FAIL。
- 複数チャンネル一括 Push（2026-12-07 追加検証）: 不具合を確認。`PushChannels()` は各チャンネルを順に `PushChannel()` へ渡すため、80 s の一括 Push では ch_0 が終端まで進んでから ch_1 が始まり、final の順序が崩れ（ch_1「よし。」が先頭から後方へ）final が 1 件増えた。input_mode=auto も一括分を判定バッファに溜めて判定がずれた。修正: `PushChannels()` 入口で全チャンネルを 1 s フレームに揃えて分割投入。回帰テスト `python/tests/test_large_push_channels.py`（2 ch・80 s、separate / mix / auto / array）で 1 s ライブ Push と final（本文・話者・時刻）完全一致、`vad_zero_padded` 0。修正前は separate・auto で FAIL。
- 未実施: Ring 容量を変えた構成（max_speech_sec 等）での実測、GitHub CI（Smoke CI は sherpa なしビルドのためこのテストはスキップされる。現在 CI は利用上限で停止中）。

### 2. FinalizeSpan の切り詰め — 要修正・再現テスト

- `FinalizeSpan()` は `ring.Start() > core_start` または audio empty のとき、fallback があれば VAD 保持音声へ切り替える。
- fallback がない場合は `Slice(pad_start, pad_end)` の clipped audio を使い、`pad_start` をリング開始位置へ進める。続く `speech_t1` も実際に得られた audio 長へ合わせて短縮されるため、入力区間の欠損が明示エラーにならず、短い final として処理され得る。
- forced VAD cut 後の継続発話では `fallback = nullptr` となる経路がある。通常条件で必ず欠損するとは断定しないが、「fallback があるので欠損は回避される」という説明は全経路には当てはまらない。
- 対応: fallback なし + ring start が要求開始位置を越える条件を fault injection で再現し、欠損を明示的に記録・通知するか、該当 span を失敗扱いにする方針を決める。「残った範囲だけを確定」を正常動作として固定しない。

### 3. Queue → SessionAudio → WAV の損失・重複監査台帳 — 設計課題

- 単純なフレーム数一致は誤りだが、SessionAudio への Append は PushPcm / PushChannels の認識処理より前に行われ、Queue は別の span を保持する。保存・復元・WAV 出力も別々の境界を持つ。
- `Seconds()` は payload の合計であり、時間軸上の gap を含まない。WAV は最大 session position まで出力し gap を 0 埋めする。
- 対応: raw input accepted / SessionAudio appended / queue submitted-completed-failed / intentional gap / WAV output frames を別々に定義し、pad・overlap・channel mix を考慮した不変条件を設計する。既存の Save/Load 往復テストだけで欠損不存在とは判定しない。

### 4. 実機・CI 検証 — 未実施（BLOCKED / 未検証）

- Media Foundation の実動作（Windows）、Windows ビルド上の全テストは未実施。GitHub Actions は利用上限のため使えず、ローカルでは mingw による構文チェックのみ。
- これはコードの FAIL ではなく、実行証拠がない BLOCKED / 未検証として扱う。未実行のテストは合格扱いにしない。Windows 実機または Actions 利用可能時に確認する。

## 検証範囲・限界

- 今回は main のソースを対象とした静的追跡。実ファイル corpus、Windows 実機、fault injection、CI の再実行は行っていない。
- 「実装候補から除外」は現時点の根拠に基づく判断であり、上記の再検討条件を満たす新しい証拠が得られた場合は再オープンする。

## 外部レビュー S-01〜S-10（2026-12-07 検証）

| ID | 判定 | 根拠・対応 |
| --- | --- | --- |
| S-01 SpillBuffer 部分書き込み | 確認・修正 | `_write_disk()` を全部か無しに: 失敗時は新規パートを削除し書き込み位置とカウンタを戻す。`r+b` + seek で書くので位置以降の残骸は読まれず次の書き込みで上書き。 |
| S-02 無音代替のメモリ迂回 | 確認・修正 | 無音は長さだけ保持（配列なし、pop で最大 1 s ずつ 0 を返す）。さらに旧コードは無音をディスクデータの後ろの別キューに置き、後から spill されたデータが無音を追い越す順序バグがあった（再現済み）。メモリ・ディスク・無音を 1 本の FIFO（`_order`）で管理。 |
| S-03 声紋 DB ラベル更新の競合 | 確認・保留 | `LabelSpeaker` 系は Refresh（ロック外）→変更→`Save()` で、間に別プロセスの Commit があると上書きし得る。窓はミリ秒単位でユーザー操作時のみ。`Commit()` への統合は声紋ストアの変更単位の再設計を要するため別途。 |
| S-04 FinalizeQueue の detach | 到達不能・変更なし | `Stop()` は `~Engine()` からのみ。callback 内の `asr_engine_destroy` は `RejectInCallback` で拒否（リーク扱い）されるため worker 自身が Stop を呼ぶ経路はない。detach は自己 join のデッドロック回避の防御。 |
| S-05 短い read | 確認・修正 | 旧コードは切り詰められたパートで EOF の空配列を返し続け無限ループ（再現済み）。欠けた分は 0 で埋め要求長を返し `lost_samples`・`last_error` に記録。読み込み OSError も同様。 |
| S-06 stop と push の競合 | 確認・修正 | 録音を buffer 受理の後に移動。stop 後に拒否された音声は録音にも入らない。 |
| S-07 feed の検証順序 | 確認・修正 | 配列入力はストリーム開始前に変換・検証（不正入力で前ストリームの結果が消えない）。 |
| S-08 WAV サイズ検査の乗算 | 実害なし・整理 | `total` は int64 で溢れるには 4.6e18 サンプル要。可読性のため除算比較に変更。 |
| S-09 WAV 出力のメモリ複製 | 保留 | 性能課題。長時間セッションのピーク RSS を計測してから。 |
| S-10 Stamp の全読み | 保留 | 性能課題。ストアサイズと確認頻度を計測してから。 |

回帰テスト: `python/tests/test_spill_integrity.py`（多パート書き込み途中の失敗、無音の順序と非保持、パート切り詰め）。旧コードでは順序テストが失敗、切り詰めテストが無限ループ。

## 残課題の対応（2026-12-07 続き）

| 項目 | 対応 |
| --- | --- |
| R-05 強制カット | 既存 `test_vad_limit`（early commit ありでカット有無の final 一致、なしで hard split）で担保済み。 |
| R-06 Flush の残り | `test_large_push` で最終 final の終端が入力終端 80.0 s（±0.05）であることを検証。 |
| Ring 容量の別構成 | `test_large_push` に max_speech_sec=5 / 60 を追加、1 s ライブと完全一致。 |
| S-06 / S-07 | 回帰テスト追加（stop 跨ぎで録音サンプル数 = ASR 入力数、不正入力で stream 未開始）。 |
| S-03 声紋 DB ラベル | `LabelSpeaker` / `RejectSpeaker` / `UnlabelSpeaker` を `ApplyLabelOp()` 経由に変更: ストアのロック内で再読込（自分の未保存分がない時）→ラベル適用→保存。書き込み失敗は従来どおり保留（`Commit(keep_unsaved)`）、ロック取得不可は従来経路。競合窓はミリ秒単位のため決定的な再現テストは無し（既存の声紋テスト 68 件で退行なし）。 |
| S-09 WAV 出力 | ヘッダの後ろへ PCM を直接書く形にし、中間の PCM 文字列を削除。ピークは保持 PCM + ファイル像の 2 倍（従来 3 倍、2 h で約 690→460 MB 見積り）。完全ストリーミング化は WritePrivateFileAtomic の書き出し API 追加が必要なため見送り。 |
| R-15 SessionAudio | 1 本の WAV に入る上限（約 37 h / 16 kHz）を超える分は保持しない（WriteWav が拒否する長さ、メモリ上限約 4.3 GB）。既存機能への影響なし。 |
| S-10 Stamp | 見積り（192 次元 × 4 B、100 人 × 20 サンプルで約 2 MB）で全読みのコストは無視できるため現状維持。 |
| R-11 W64 / RF64 / AIFF | `test_decode_containers.py`（合成ファイルで正常・1/2/1000 バイト切り詰め）。W64 は切り詰めを検出できていなかった（dr_wav がデータ長を詰める）→ W64 データチャンクの 64 bit 宣言長を照合して修正。RF64 / AIFF は既存の宣言フレーム数比較で検出。 |
| 未着手 | R-09/R-10（MP3/Ogg 宣言長）、R-12（Windows 実機）、R-13/R-14/R-17（欠損区間メタデータ・キュー不変条件）、CI。 |

## 再レビュー対応（2026-12-07、上記 S-03 / S-06 の記述を以下で更新）

| 項目 | 指摘 | 対応 |
| --- | --- | --- |
| S-06 | buffer 受理後〜録音前に stop が割り込むと、ASR には渡り録音には残らない（recorder は閉じた後の write を黙って捨てる） | `push` の buffer 投入と録音を `_push_lock` で一体化し、`stop` / `abort` は同じロック下で buffer を閉じる。受理済みの push は録音されてから閉じ、閉じた後の push は録音もされない。テスト `test_stop_waits_for_a_push_in_flight`: 録音 write 中で止めた push に対し stop が待つこと、ASR 受信 PCM と WAV PCM の完全一致を強制タイミングで検証（旧コードで FAIL）。 |
| S-03 | (1) Open の読み込みと Stamp がロック外で、古い内容に新しい Stamp が付き得る (2) ロック取得失敗時のフォールバックが再読込なしで保存 | (1) Stamp を読み込みの**前**に取る: 間の書き込みは次の Refresh / Commit で差分として再読込される（古い内容と新しい Stamp の組は生じない）。(2) ファイルがありロックを取れない時は書かずにエラー（"voiceprint store busy"）。ファイル無し / 読み取り専用はメモリのみ（書き込みなし）。2 プロセス同時更新の決定的テストは未作成（既存 `test_two_holders_do_not_undo_each_other` は逐次）。 |
| S-01 | 例外なしの短い write | `write()` の戻り値を照合し不一致は OSError としてロールバック。テスト `test_short_write_rolls_back`。 |
| R-11 | W64 宣言長が 24 未満 | 0 / 10 / 23 で拒否されることをテスト（dr_wav が既に拒否）。テストはネイティブデコーダ有効のローカル環境で実行済み。 |
| R-15 | 上限超過が通知されない | `SessionAudio::Dropped()` を stats_json `session_audio_dropped`（サンプル数）で公開。 |
| S-09 | WAV 全体をメモリに保持 | 現状維持（ピーク 2 倍）。完全ストリーミングは原子的書き出しの API 追加が必要。長時間録音のピーク RSS 実測後に判断。 |
| S-10 | — | 現状維持（変更なし）。 |

## 再々レビュー対応（2026-12-07）

| 項目 | 対応 |
| --- | --- |
| push のコールバック再入 | 確認（旧コードで `on_event` → `stop()` がデッドロック、テストがハング）。録音失敗はロック内でエラー文字列だけ確定し、`record_failed` イベントはロック解放後に送る。テスト `test_stop_from_on_event_after_record_failure`。 |
| 声紋 DB の 2 プロセス同時更新 | テスト `test_two_processes_writing_at_once_keep_both`: 2 プロセスが開始ファイルを合図に同時に 4 件ずつ登録・改名し、8 件すべてが正しい名前で残ることを確認（`vpdb_child.py`）。対象は Commit 経路（登録・改名）。エンジンのラベル操作は同じ `Commit()` を通る。 |
| SessionAudio の Dropped | 仕様を確定: 「いま保持している音声に欠けている量」。保持音声を入れ替えた時（`Clear(keep_position=false)` / `LoadBytes`）に 0 へ戻し、保存しない（保存されたセッションには欠落音声が含まれないため、形式は変更なし・互換性影響なし）。 |
| push のロック保持時間 | `StreamingSession.push` は単一 producer（音声コールバック 1 本）を前提とする API。ロック中の処理はメモリ投入、または spill 時のディスク書き込みと録音書き込み（100 ms チャンクで数十 µs〜数 ms）で、競合相手は `stop` / `abort` だけ。複数 producer での同時 push は直列化され順序も保証されないため、非対応と明記する（測定は行っていない）。 |
- 追記（同日、再レビュー 2）: 録音書き込み失敗時に Recorder の参照だけ捨ててファイルが開いたまま残っていた → push ロック解放後に失敗した Recorder を close（close の例外は record_failed の文言に追記）。テスト `test_failed_recorder_is_closed`。2 プロセステストは sleep を廃し、各子プロセスがストアを開いた後の準備完了ファイルを親が待つバリア方式に変更。Dropped のリセット仕様は C++ 単体テスト `TestSessionAudioDropped`（上限直前から Append / AppendMean で計上、Clear(true) で保持、LoadBytes / Clear(false) で 0）で固定。
- 追記（再レビュー 3）: 2 プロセステストは try/finally で子プロセスを回収（terminate → 5 s 後 kill）。Recorder の close 失敗は record_failed に追記するのみ（OS がハンドル解放に失敗した場合の保証は不可、異常系として記録）。

## プロダクトレベルレビュー対応（2026-12-07）

| ID | 判定 | 対応 |
| --- | --- | --- |
| P1-01/02 ワーカー例外で未処理キューを破棄 | 確認・修正 | 例外時は buffer を閉じて受付を止め、失敗チャンク＋キューを `<録音 or spill_dir/一時>.unprocessed-*.wav` に退避。`session_failed` に `processed_seconds`（セッション軸の開始位置＝二重処理しない再開点）・`unprocessed_seconds`・`salvage_path`・`recoverable` を付与し、`status()` に `unprocessed_seconds` / `salvage_path`（`lost_seconds` とは別）。テスト `test_worker_failure_keeps_undecoded_audio`（退避 WAV が未処理部分と完全一致）。 |
| P1-03 CI 失敗 | 環境起因 | GitHub Actions の利用上限で runner 未割当（runner_id=0, steps なし）。コード由来ではない。ローカルで build / ctest / golden / bench / python 全件と mingw 構文チェックを実施。 |
| P2-01 start 失敗時の後始末 | 確認・修正 | start をトランザクション化: 途中失敗で Recorder / Journal を閉じ、buffer を閉じ、スレッド無しで例外を再送出。テスト `test_failed_start_leaves_nothing_open`。 |
| P2-02 ワーカー上の on_event から stop() | 確認・修正 | 自己 join せず buffer を閉じて戻る。ワーカーが残りを処理・flush し、Sink を閉じてから停止状態になる。テスト `test_stop_from_on_event_on_the_worker`（15 回連続 PASS）。 |
| P2-03 WAV 全体をメモリ構築 | 修正 | `WritePrivateFileAtomicStream()`（一時ファイル→原子置換、ByteSink に分割書き込み）を追加し、WriteWav は 64 K サンプル単位で書く。ロックはブロックのコピー中のみ（音声経路の Append を止めない）。書き込み中に Clear / LoadBytes されたら失敗（世代番号）。実測: 2 h（230 MB）書き出しでピーク RSS 増加 0（保持 259 MB のまま、旧方式は +約 460 MB 見積り）。テスト `TestSessionAudioWavStreamed`（ブロック境界・無音区間の値一致）。 |
| P2-04 Stamp の空文字が「不存在」と「読めない」を区別しない | 確認・修正 | 読めないファイルは専用の Stamp（どの Stamp とも一致しない）。Refresh はエラーを返し、Commit は書かずに失敗する。root 権限のテスト環境では読めないファイルを作れないため単体テストは無し。 |
| P2-05 64 bit ハッシュ | 現状維持 | FNV-1a 64 + 長さ。意図しない衝突確率は約 2^-64（同一長さ前提）で、Stamp は改ざん検知ではなく「他の保持者が書いたか」の判定。暗号化保存は毎回別バイト列。 |

### 性能（このコンテナ、x86_64 4 コア。目標機 i5-10310U ではない）

- SpillBuffer: 1 h 分（230 MB）を 100 ms チャンクで投入 → 書き込み 452 MB/s、読み出し 1754 MB/s、push p50 0.013 ms / p99 0.055 ms / 最大 0.4 ms、全サンプル回収、ピーク RSS 39 MB。
- 会議評価（ja_meet_tight 9 本、`eval_native_meeting.py`、本コンテナ）: DER live/relabel 0.428 / 0.339（混同 0.291 / 0.202、欠落 0.129、誤検出 0.008）、話者数 正解 31 / live 43 / relabel 35、CER 0.1227、cpCER 0.602 / 0.410。Phase 24 の JVNV 6 会議（DER 0.066）とは別の難条件セットで直接比較不可。今回の変更は推論経路に触れない（golden 一致で確認）。目標機（i5-10310U）での再測定は未実施。

### 再レビュー対応（2026-12-07）

| 指摘 | 対応 |
|---|---|
| Salvage が未処理キューを一括で RAM に戻す | 退避 WAV を先に開き、`pop()` ごとに逐次書き込み。1 時間分（3600 s）退避でピーク RSS 39 MB → 39 MB（増加なし、本コンテナ） |
| 退避先の書き込み失敗 | 開けない場合は一時ディレクトリへ切替。書き込み途中の失敗では残りを数えて `salvaged_seconds` / `salvage_error` を報告（RAM に溜めない方針のため残りは保持しない） |
| 退避ファイル名の衝突 | `AudioRecorder` を排他作成（`xb`）にし、同名時は連番で再試行 |
| `status()` に退避失敗理由がない | `SessionStatus.salvage_error` を追加 |
| `_close_sinks()` の部分失敗 | recorder / journal を個別に閉じ、最初の例外を後で送出。ワーカー内 stop では例外を `record_error` で通知し、停止状態は必ず確定 |

未対応（環境依存）: Windows 実機での WAV 書き出し異常系・声紋 DB の多プロセス競合・目標機 RTF/RSS は実機測定待ち。ja_meet_tight の話者混同・過剰検出は別課題。

### 全域レビュー対応（2026-12-07）

検証結果と対応。「設計どおり」はコードを確認し、指摘の前提が当たらないもの。

| 指摘 | 判定 | 対応 |
|---|---|---|
| 録音と ASR 入力の不一致（spill 上限で無音化） | 妥当 | `lost` のチャンクは録音にも同じ無音を書く |
| pause と push の競合 | 妥当 | pause/resume を `_push_lock` 下に、push はロック内で再確認 |
| Journal 失敗時のハンドル | 妥当 | 失敗した journal をその場で close |
| Recorder の短い書き込み | 一部妥当 | 全量書き込みループ。失敗時はチャンクの途中書きを切り詰めヘッダと一致。初期化失敗で close/削除、flush 失敗でも close |
| P1-01 Salvage 失敗で元音声消失 | 妥当 | 失敗時は残りを spill に保持（cleanup しない）。`retry_salvage()` で再出力、次の `start()` で破棄 |
| P1-02 FinalizeSpan の黙った切り詰め | 妥当 | `stats_json.span_head_lost_sec` と audit `trimmed` で計上（リング容量は最長発話+余裕のため通常 0） |
| P1-03 interleaved の全量複製 | 妥当 | 1 秒ずつ分離して PushChannels（結果は同一：内部も 1 秒フレーム） |
| P1-04 チャンネル数上限 | 妥当 | `Engine::kMaxInputChannels = 64` を PushChannels で共通検証 |
| P1-05 設定値範囲 | 妥当 | `OptionRangeError`：parallel_workers ≤64、asr_pool_threads/num_threads_asr ≤256、max_speech_sec ≤600、speech_pad_sec ±10、early_commit 積 ≤600、asr_languages ≤8 → 超過は Init 失敗 |
| P2-28 enum 不正値 | 妥当 | 動作は既定のまま、`unknown options` 警告に出す |
| P1-06 callback 内 close | 妥当 | Python は callback 内 close を RuntimeError で拒否（ハンドル保持）。`__del__` で破棄できない場合は callback を保持 |
| P1-07 デコードのメモリ | 妥当 | WAV/FLAC/MP3 はファイルから直接読む（ファイル全体のコピーなし）。2 h WAV のピーク RSS 919 → 479 MB（PCM 分のみ）。40 WAV＋FLAC/MP3/W64/ID3/切断ファイルでメモリ経由と完全一致。Ogg/CAF/MF は従来どおり。PCM 全量を返す API のため、さらなる削減はチャンク API が必要 |
| P1-08 声紋登録のメモリ | 妥当 | サンプルレート 8k–192k、1 回 30 分まで（再サンプル前に検査） |
| P2-09 journal 途中行破損 | 設計どおり | 以降は最後の正常 final から再認識するため欠落しない（docstring に明記） |
| P2-10/11/12 recover_segments | 妥当 | engine を close、16 kHz 以外と chunk≤0 を拒否 |
| P2-13/14 Archive 平文 | 妥当 | `WipeEntriesOnExit`（RAII）で全経路 wipe |
| P2-15/16/17 file_io | 妥当 | produce 例外時も一時ファイル削除、POSIX は rename 後に親ディレクトリ fsync、ReadFileBytes の FILE を RAII |
| P2-18/36 MasterKey 書き込み | 妥当 | 全量ループ＋EINTR、失敗時は自作ファイルを削除 |
| P2-19 空データ seal | 妥当 | 長さ 0 は空文字列を明示構築 |
| P2-20 WAV 出力の Span 走査 | 妥当 | 時間順カーソルで O(Span+ブロック) |
| P2-22/23 Transcriber | 妥当 | push 失敗でストリームを閉じる。wait_text が False（タイムアウト）なら TimeoutError（ストリームは維持、finish 再呼び出し可） |
| P2-25 int32 ループ | 妥当 | int64 カウンタ |
| P2-26/27 スレッド生成失敗 | 妥当 | Joiner を生成前に配置、pool は起動できた分で継続 |
| P2-34 声紋 DB 読取不能で status 正常 | 妥当 | 一時的に読めないときは list/get 等も ASR_ERR_IO（古い内容を返さない）。開けないストア（Locked）は従来どおり status/reload が拒否、list は空 |
| P2-35 暗号化の平文フォールバック | 一部妥当 | passphrase 指定時は既定で例外。`allow_plain` で明示可 |
| P3-01 Stamp の長さ 0 | 妥当 | wipe 前に長さを保存 |
| P2-08 spill 容量説明 | 妥当 | 3.84 MB/分（4 時間 ≈ 922 MB）に訂正 |
| P2-05 close 前の参照解除 | 設計どおり | Python の close は失敗してもハンドルを閉じるため再試行対象がない |
| P2-21 セッション音声上限 | 妥当 | `storage.session_audio_max_hours`（既定 12 h ≈ 1.4 GB、0 で上限約 35 h：保存セッション 4 GB に収まる長さ）。超過分は `session_audio_dropped` に計上 |
| P2-29 mix の逆位相 | 妥当 | 動作は変えず、チャンネル平均が無相関時の 1/4 未満に落ちた区間を `stats_json.mix_cancelled_sec` に計上（同相 0 s／逆位相 5 s を確認） |
| P2-31 MF タイムスタンプ | 妥当 | サンプル時刻の 50 ms 以上の欠落を無音で埋め、時間軸を保つ（Windows 実機未検証、構文確認のみ） |
| P2-32 言語モデル数 | 対応済 | asr_languages 上限 8 |
| P2-33 話者数 | 設計どおり | 既定 `diarization.soft_cap=32` でプロトタイプ数は上限内に統合される |

### 再レビュー（main be21b26）

| 指摘 | 判定 | 対応 |
|---|---|---|
| salvage の close 失敗で spill 喪失 | 妥当 | spill は読み取り専用で書き出し、WAV を再オープンしてフレーム数一致を確認してから破棄。失敗時は不完全ファイルを消して spill を保持し `retry_salvage()` 可 |
| Transcriber.close の状態順序 | 妥当 | engine.close 成功後に closed を立てる |
| feed の push 例外 | 妥当 | 例外時はストリームを閉じてから再送出 |
| 平文フォールバック | 妥当 | `write_sealed` は sealer 不在で例外。平文は `allow_plain=True` 指定時のみ（bench は明示） |
| FinalizeSpan の欠落 | 妥当 | AsrEvent 末尾に `lost_head_sec` 追加。Python は final に `lost_head_sec`、C# は `LostHeadSec` |
| SEA_SET_INT32 の範囲 | 妥当 | int32 範囲外／NaN は変換前にエラー |
| enroll 境界 | 妥当 | ちょうど上限秒は許可（`>` 判定） |
| Recorder fsync 失敗 | 妥当 | EINVAL/ENOTSUP 以外は呼び出し側へ例外 |
| ファイル decode・SessionAudio 上限・逆位相・MF・soft cap | 対応済 | ブランチ 606f316 で対応（上表） |

### 再々レビュー（9effaf1）

| 指摘 | 判定 | 対応 |
|---|---|---|
| held_chunks の短い read | 妥当（P1） | 要求量に満たない read・パート不足は OSError。salvage は失敗扱いで spill を保持し、復元後の `retry_salvage()` で全量を書く（ライブ排出 `pop()` は従来どおり欠損を無音で時間軸維持） |
| Transcriber.close の失敗時状態 | 妥当 | engine.close 成功後に Python 側状態をクリア（拒否時は全状態維持） |
| 整数オプションの小数 | 保留 | 既存設定の互換を壊すため切り捨てのまま |
| SessionStore の平文許可 | 設計どおり | bench 専用。製品 API の `write_sealed` は既定で暗号化必須 |
| P2-29 逆位相 | 表現訂正 | 「検出のみ（防止はしない）」。対処は `input_mode=separate` |
| Ogg/CAF/MF 全量読込・PCM 全量保持・Windows 実機・lost_head_sec の実入力検証 | 未対応 | チャンク API・実機検証が必要なため次段階 |

### 残課題の対応（推奨順）

| 項目 | 対応 |
|---|---|
| CAF の全量読込 | WAV/FLAC/MP3 と同じくファイルから直接、ブロック単位で読む（全ビット深度・両エンディアン・サイズ不明でメモリ経路と一致を確認） |
| Ogg / M4A / AAC / WMA の全量読込 | 見送り：圧縮形式でファイルは PCM の 1/10 以下。ピークは PCM が支配する |
| lost_head_sec の実入力検証 | 見送り：リングは最長発話（max_speech / early commit 強制長）+ パッドを保持する設計で、通常入力では発生しない防御経路。ABI 伝達はテスト済み |
| PCM 全量保持 | 次段階：チャンク単位デコード API（open/read/close）の新設が必要（ABI 追加） |
| Windows MF 実機・整数オプションの小数 | 実機待ち／互換性のため保留 |

### チャンク単位デコード API

`asr_audio_reader_open/_read/_close`（C#: `AudioFileReader`、Python: `audio_io.AudioReader` / `iter_audio`）。
WAV/FLAC/MP3/CAF はファイルから直接ブロック単位で読み、一括デコードも同じリーダーを排出する実装に統一（二重実装なし）。
52 ファイル（WAV 40・FLAC/MP3/W64/ID3/AIFF/Ogg/ADPCM/24bit/float/途中切れ）でブロック長 7/4096/160000 とも一括デコードとサンプル・エラーが完全一致。
1 時間 48 kHz ステレオ WAV のピーク RSS 1357 MB → 40 MB。`Transcriber.transcribe(path)` はこれで逐次処理（16 kHz・44.1 kHz ステレオで従来と同一テキスト）。
途中切れファイルのエラーは末尾で発生する（それまでのイベントは出る）。

### 残課題の対応（続き）

| 項目 | 対応 |
|---|---|
| デコーダの故障注入（ASan/UBSan） | 実ファイル 15 本 × 破損・切り詰め 60 通り = 900 件で一括／ブロック読みを比較。不一致 0 |
| stb_vorbis の不具合（ファジングで発見） | 開けない Ogg で一時メモリがリーク → 自前バッファ（`stb_vorbis_alloc`、最大 64 MB まで拡張）で解決。そのバッファ使用時に負のサイズが境界チェックを通る問題 → `setup_malloc` / `setup_temp_malloc` に 1 行ガード（third_party/audio_decoders/README.md に記録） |
| lost_head_sec の表示・保存 | bench の行に「先頭欠落」バッジ、保存 JSON・エクスポートに `lost_head_sec`、Python `Segment.lost_head_sec`（transcript JSON にも出力。バイナリのセッション形式は互換のため変更なし） |

### プロダクトレビュー（main 8f51bd8）

| 指摘 | 対応 |
|---|---|
| P1-01 CAF フラグ | Float/LittleEndian 以外のフラグ・framesPerPacket≠1 は ASR_ERR_UNSUPPORTED |
| P1-02 MF の無音補完上限 | 埋められない欠落はデコード全体をエラー（時間軸を詰めない）。補完量は `silence_frames` / `inserted_silence_sec` |
| P1-03 チャンネル上限 | 全デコーダ共通 `CheckFormat`（1〜64 ch、1 kHz〜768 kHz：923cb84 対応で変更）をバッファ確保前に適用 |
| P1-04 Ogg の終端 | デコーダエラー・EOS 最終ページ・ファイル終端一致・granule とのサンプル数一致を検査。切れた Ogg は ASR_ERR_FORMAT |
| P2-01 Reader のエラー保持 | 失敗・終端は保持（以後同じエラー／0）。`asr_audio_reader_status` で状態 |
| P2-02 Python ブロック | 10 秒かつ最大 4 MB。`AudioReader.read` は 1 回 64 MB まで |
| P2-03 Ogg/MF 全量 PCM | Ogg は圧縮データから逐次、MF は 1 サンプルずつ（`MemReader` は開けないファイルの予備経路のみ） |
| P2-04 MF RAII | Lock/Unlock、COM・MFStartup、ComPtr（コピー禁止・Reset）を RAII 化 |
| P2-05 AudioIntegrity | `Transcript.integrity`（デコーダ・エンジンの欠落情報、`complete`）。docs/LIBRARY.md |
| P3-01/02 C API | 出力はエラー時も初期化、状態 ASR_AUDIO_READING/ENDED/FAILED |
| P3-03 Python read 上限 | 上記 |
| P3-04/05 C# | `AsrAudioReaderHandle`（SafeHandle）、エラーバッファ再利用、`Status()` |
| P3-06/07 | Source/Reader（形式ごと）/MemReader（予備）に整理、MF の資源は RAII |
| P3-08 | C# と Python で 6 形式（FLAC/MP3/Ogg/24bit WAV/CAF）の SHA-256 一致を確認 |
| P3-09 | 破損状態の遷移テスト（Python）、ASan/UBSan 破損入力 960 件（stb 内の負数シフト警告のみ、無害） |
| P3-10 | docs/LIBRARY.md に形式ごとの保持量を明記 |
| Windows 実機 | MF は mingw 構文確認のみ（実機未検証） |

## 923cb84 レビュー対応

| 指摘 | 対応 |
|---|---|
| P1 CAF フラグ | Core Audio 形式の SignedInteger(4)/Packed(8)/AlignedHigh(16)/NonMixable(64) を受理。NonInterleaved(32)・未知ビット・符号なし整数は UNSUPPORTED、float かつ signed は FORMAT。ffmpeg 出力 CAF（s16le/s16be/s24le/s32be/f32le/f64be）の相互運用テスト |
| P1 MF タイムスタンプ | 逆行・非有限は FORMAT。補完量は double で範囲確認後に整数化（2^40 フレームの時間軸上限、オーバーフローなし） |
| P2 Reader 例外 | `Read` 内の例外（bad_alloc 等）は Failed に固定、ASR_ERR_INTERNAL |
| P2 Integrity | `complete` は丸め前の値で判定、表示のみ 3 桁丸め。`decoded_frames` → `output_frames`（補完無音込み）/`source_frames` |
| P2 再 Open | `Open` で内部状態・カウンタを全て初期化 |
| P2 MF スレッド | open/read/close は同一スレッド（C ヘッダ・C#・Python に明記）。他スレッドの read は ASR_ERR_INVALID_ARGUMENT |
| P2 上限分離 | 全量デコードは kMaxSamples、逐次リーダー（MF・CAF）は時間軸上限 2^40 フレームのみ |
| P3 Ogg 保持量 | 圧縮データを保持してデコード、512 MB まで（超過は UNSUPPORTED、FLAC/WAV 変換を案内） |
| P3 サンプルレート | 1 kHz〜768 kHz（0 以下は FORMAT、範囲外は UNSUPPORTED） |
| P3 MemReader | 削除。開けないファイルは全量デコードのエラーをそのまま返す |
| 自動比較テスト | `test_csharp_reader_parity.py`：.NET SDK と ffmpeg があれば C# と Python の 6 形式 SHA-256 一致を検査 |

## 19dea4f 全域レビュー対応

| ID | 対応 |
|---|---|
| F-01 FinalizeQueue | `Submit` は確保を先に済ませ、カウンタ増加は最後（例外なし）。`pool_q_` 投入失敗はジョブを残して自前デコードに戻す。operator new 失敗注入テスト（旧コードは WaitIdle で停止、修正後は正常） |
| F-02 Voiceprint 登録 | `AudioFileReader` でブロック読み。長さが書かれた形式は開いた時点、無い形式（MP3 等）は読み込み中に 30 分超を検出して中止。全量デコードしない |
| F-03 Session Archive | セッション音声上限を保存上限（4 GB − 256 MB）から逆算（約 35 h / 16 kHz、保持 ≈ 3.75 GB）。`WriteArchive` は書き込み前にサイズを検査（読み戻せない大きさは書かない）、エントリを 1 つずつ消費して解放（ピーク ≈ 符号化 + 暗号化の 2 倍）、`SaveBytes` は一括確保 |
| F-04 Settings Import | 適用前に置き換える辞書・ホットワード・同音異義語・話者名を保存し、後続失敗時に戻す。声紋は失敗し得る最後の段（自身でロールバック）、options は検証済みで失敗しない最後に移動 |
| F-05 Python レート | `check_sample_rate`：整数 1 kHz〜768 kHz（bool・小数・NaN・文字列・範囲外は ValueError）。`Resampler`・`load_audio`・`feed` 共通 |
| F-06 MF 解放スレッド | 他スレッド（.NET ファイナライザ等）からの close でもデコーダは解放、開いたスレッドの COM 初期化のみ残る旨を C ヘッダ・C# に明記。Windows 実機は未検証 |
| F-07 C API 例外境界 | Reader の open/read、decode_file/memory、file_seal/unseal、optimize_model に `catch (...)`。`AudioFileReader::Read` も非標準例外で Failed に固定 |

## c4a49a8 レビュー対応

| ID | 対応 |
|---|---|
| N-01 声紋登録のメモリ | 読み込みながらモノラル化・16 kHz 化（`StreamLinearResampler`、従来の全体リサンプルとビット一致をユニットテストで確認）。保持は入力レートによらず最大 30 分 × 16 kHz（約 115 MB） |
| N-02 設定インポート | 声紋も置き換え前の内容を保存し、後続（options）失敗時に戻す。開けない声紋ストアで失敗させ、先に置き換えたホットワードが戻るテスト。options は実行時キーのみ適用で値は寛容に解釈されるため値域で失敗しない |
| N-03 FinalizeQueue 起動 | pool 用の領域をスレッド起動前に確保、プールスレッド起動の例外は種類を問わず縮退運転。起動時の確保失敗注入テスト |
| N-04 Archive サイズ計算 | 加算をオーバーフロー検査付きに、size_t 超過も拒否 |
| N-05 保存失敗時 | 書き込み失敗で一時ファイルが残らないテスト。暗号化失敗時は平文を消去済み（既存） |
| N-06 MF 解放 | 別スレッド close 時に残る COM 初期化はそのスレッドの終了で解放される旨を明記（設計上の仕様）。Windows 実機は未検証 |
| N-07 破損ファイル登録 | 登録は全体を読み終えてから。途中で切れたファイルは ASR_ERR_FORMAT で何も登録されない（テスト追加） |

## 621f454 レビュー対応

| ID | 対応 |
|---|---|
| R-01 声紋バックアップ | 現在のストアを読めない場合は変更開始前に中止（空ストアは空ストアのバイト列として明示的に保存）。復元に失敗した要素は `could not put back: …` としてエラーに含める |
| R-02 ロールバック試験 | 適用処理を `SettingsTarget` 経由の `ApplySettingsTo`（settings_apply.cpp）に分離し、偽ターゲットで各段（辞書・ホットワード・同音異義語・話者・声紋・options・声紋読み出し）を失敗させ全要素が元に戻ること、復元失敗が報告されることをユニットテストで確認 |
| R-03 リサンプラ | 8 k / 44.1 k / 192 kHz 各 60 秒、ランダム分割（8192 境界含む）でビット一致と保持量（1 ブロック程度）を確認 |
| R-04 FinalizeQueue | Stop はスレッドをロック下で取り出して外で join（Stop 同士・Stop 中の Submit が同じスレッドを扱わない）。Stop 中の Submit は例外。worker/pool 起動の確保失敗注入（std::thread 生成時の確保を含む）、Stop×Submit 競合テスト（TSan で警告なし）。Configure は Submit と並行しない契約を明記 |
| R-05 Archive | 暗号化オーバーヘッド加算も検査付き |
| R-06 書き込み失敗 | 既存アーカイブがサイズ拒否・rename 失敗（同名フォルダ）後も無傷、一時ファイルが残らないことをテスト。書き込み途中のディスク不足等は注入手段がなく未検証 |
| R-07 Windows MF | 実機がないため未検証（継続課題） |
| R-08 破損ファイル登録 | WAV / FLAC / CAF の途中切断で何も登録されないことをテスト。MP3 は長さを持たないため切断を検出できない（末尾までの音声で登録される） |

## Speed/memory review of a3d4d8a (PERF-01..16)

Measured on this container (no `perf`; RSS sampling + microbenchmarks). Baseline full run
(`asr_events_jsonl`, diarization, 289 s audio): wall 18.1 s, CPU 62.2 s, maxRSS 618 MB.

| Item | Status | Notes |
|---|---|---|
| PERF-01 session save memory | done (Linux/OpenSSL); partial (Windows CNG) | Correction (review of 050a08f): the earlier "the 7.5 GB claim does not hold" was wrong. While saving, the held PCM, the `SaveBytes` string and the archive buffer all lived at once: up to 3 × 3.75 GiB at the audio cap, of which +7.5 GiB was added by the export. Now the audio entry is written straight from `SessionAudio` into the archive buffer (`ArchiveEntry::stream`, `SessionAudio::Extent`/`AppendSave`: a prefix of the held audio, taken under its lock; a replaced session fails the save), and sealing is in place. 20 min session (36 MB file): export peak +75 MB → +73 MB (050a08f, sealing only) → +38 MB (1× the audio), 0.22 s → 0.15 s. Windows CNG still encrypts from a wiped temporary copy (in-place CNG not verified on hardware), so its peak there is 2×. A streamed (chunked) cipher format would bring it to a fixed size; deferred (format change). Review of 10eba88 (all four points held and are fixed): (1) the save held the audio lock for the whole encode, so a 60 min save stalled `Append` up to 177 ms; per-block locking alone did not help (the lock is re-taken at once and `Append` starves), so now only a 64k-sample `memcpy` runs under the lock and the encoding outside it: worst `Append` wait during a 60 min save 0.08–0.93 ms (0.04 ms with no save), save 0.18 → 0.26 s. (2) `SaveBytes` ignored a failed `AppendSave` after a concurrent `Clear` and returned empty: it now retries with a fresh extent (one moment, as before). (3) `Empty()` and `Extent()` were two snapshots: the export now takes one extent and decides on its sample count (and the manifest's `audio_sec` comes from it). (4) A stream callback that fails, writes the wrong size or throws: the archive buffer and the block copy are wiped (also on an exception), the existing file is kept and no temporary file is left (unit test); `EncodeArchive` refuses streamed entries. Concurrent Append/Begin/Clear/SaveBytes/LoadBytes checked under TSan. Not measured: Windows CNG peak (no hardware); long-session RSS beyond 20 min (the per-copy accounting above is size-independent). |
| PERF-02 PCM ring | deferred | Erase only when size > 2·cap: amortized O(1). |
| PERF-03/04 incremental turn / early commit | deferred | Copy + FindQuietFrame on a 30 s window: 0.462 ms per call, ≈0.2 % of one core at 250 ms intervals. |
| PERF-05 conditioning buffers | deferred | Same order as PERF-03; no measurable cost. |
| PERF-06 single-allocation padding | done (Python) | `decode.py`: min-length, lead and tail padding in one `np.zeros` (was up to three copies); output equal in value and dtype (checked on float32/float64, 5 sizes × 5 pad cases). C++ path unchanged. |
| PERF-07 re-decode telemetry/budget | deferred | Adds a stats field to the C ABI; not needed for a fix. |
| PERF-08 similarity scratch | deferred | Few speakers × dim 192: negligible. |
| PERF-09 fingerprint FFT | done (partial) | Window hoisted out of the per-bin loop (removes bins·nfft cos calls); same products in the same order, bit-identical. Used only when the speaker model is missing; a real FFT is deferred. |
| PERF-10 global memory budget | deferred | A byte budget by default changes behavior; needs real-hardware numbers. |
| PERF-11..16 Python copies/ring/jobs/scratch/spill | deferred | Not on the hot path in the measured runs (wall dominated by native decode). |

## Speed/memory review of dc945ea (PERF-17..26)

| Item | Status | Notes |
|---|---|---|
| PERF-17/18 AuxIVA / crosstalk front erase | done | `pending_` was erased per hop (O(n²/hop) for a long push). Now hops are consumed by offset and erased once per push (`Drain`); AuxIVA's per-frame `vnew` is a reused member. Output bit-identical (60 s stereo, 100 ms chunks and one push). One 60 s push: AuxIVA 1316 → 989 ms, crosstalk 1308 → 427 ms; 100 ms chunks unchanged (pending is then < 1 chunk). |
| PERF-19 FindTurnCut scratch | done | `left`/`right`/`w` reused across the pauses of one call (were allocated per pause). Same values. The call itself is ~0.46 ms every 250 ms (measured in PERF-03); embedding inference dominates. |
| PERF-20 SeedPlanWindows | deferred | Once per segment, a few dozen ints. |
| PERF-21 Python array copies | deferred | PERF-06 removed the padding copies; the rest is off the hot path (wall dominated by native decode). |
| PERF-22 parallelism | done (visibility) | Already bounded: `asr_pool_threads=0` gives each pooled decode min(num_threads_asr, cores/2 with partials, else cores/pool) threads (docs/CPU_OVERSUBSCRIPTION.md, B1 grid). Stats JSON now reports `pool_asr_threads` next to `pool_workers` (JSON key only; C ABI unchanged). 4 cores, defaults: 3 workers × 2 threads, the B1-measured choice with partials on. |
| PERF-23 long-session buffers | analysed | Session audio 2 B/sample (≤ 3.75 GiB cap; save adds 1×, PERF-01), stream ring bounded, embed cache bounded by `embed_cache_max`, relabel history ≤ `relabel_max_items` (20000 × 192 doubles ≈ 30 MB). No unbounded buffer found. |
| PERF-24 embed cache | done earlier | Bounded (`embed_cache_max`), hit rate in stats (`embed_calls`, `embed_cache_hits`). |
| PERF-25 live relabel | done | Average-linkage merge scanned all pairs per merge: O(m³). Measured with `asr_parity_tool relabel` (2.5 s pieces, 4 speakers, worst-case micro count): 120 / 480 / 1440 / 2880 pieces (5 / 20 / 60 / 120 min) 0.015 / 0.088 / 0.92 / 4.24 s → 0.016 / 0.052 / 0.27 / 1.03 s, labels identical. Each row now keeps its best partner (first max, as the full scan) and a merge recomputes only the rows it touched; the B matrix is filled once per pair (symmetric). It runs every `live_relabel_sec` (30 s) on the finalization worker, so at 2 h it held finals ~4 s; now ~1 s (whole-tool time; RelabelAuto alone 0.37 s, see "Remaining issues"). Still superlinear (B fill O(m²·dim)); an incremental relabel is deferred. |
| PERF-26 resampler | done earlier | `StreamLinearResampler` is streaming, bit-identical to `ResampleLinear` (N-01 tests). |

### Review of 4a07486 (follow-up)

| Point | Verdict | Change |
|---|---|---|
| PERF-17/18 gain on the product path | held | `PushChannels` cuts input to ≤ 1 s, so the 60 s single push is not the product path. Old vs new (same 60 s stereo): 100 ms chunks AuxIVA 953 / 994 ms, crosstalk 278 / 304 ms; 1 s chunks 957 / 966, 281 / 284 (noise); one 60 s push 1185 / 979, 1993 / 288. The change only removes the long-push worst case; it is not a real-time speed-up. Output identical in all three. Unit test: output identical for 333-sample, 100 ms, 1 s and one-push cuts. |
| AuxIVA `vnew.assign` zero fill | held | `resize`: every element is written before it is read; output identical. |
| Relabel peak memory (PERF-23 missed it) | held | The merge matrix is m × m doubles per clustering run, m = micro clusters ≤ `relabel_max_items` (20000): up to ~3 GB. Micro clusters are now capped at 3072 (≤ 72 MB a matrix); past the cap a long piece joins its nearest micro cluster (live `Record` and the consensus `micro_at` alike). Labels unchanged below the cap (worst case one micro per 2.5 s piece: ~2 h). Measured with `asr_parity_tool relabel` (worst case): 2880 / 6000 / 20000 pieces 1.0 / 3.7 / 11.5 s, peak RSS 128 / 129 / 218 MB (including the 30 MB input line). The python reference has no cap, so parity holds only below it. |
| Relabel time | held, partly fixed | Still superlinear (matrix fill m²·dim, `micro_at` n·m·dim). Live relabel waited `live_relabel_sec × max(1, history/2880)` (×3 with consensus); since "Remaining issues" only consensus scales; deterministic (history size, no wall clock). An incremental relabel remains deferred. |
| C++ vs python relabel equality | held | New randomized test (6 cases: 12–300 pieces, 2–5 voices, thresholds 0.2–0.5, centring on/off, exact repeated embeddings for ties) compares the parity tool with the python full scan; plus a cap test (3300 one-micro pieces, every piece labeled). |
| TurnCut workspace across calls | deferred | One call costs ~0.46 ms every 250 ms; a shared workspace needs locking (the clusterer is read from two threads). |
| `EngineStats` field in the middle | held | `pool_asr_threads` moved to the end of the struct (earlier members keep their offsets). |
| CI red (windows-x64, cmake-abi-shell) | not a code result | The jobs never started (no runner, no steps): usage limit. Checked locally: Linux build, mingw syntax check. |

### Review of e0b7fc0 (follow-up)

| Point | Verdict | Change |
|---|---|---|
| Consensus `S` matrix unbounded | held | A (atoms: label combinations over the 9 runs) was not capped: A × A doubles, up to the history size. Now A > 3072 keeps the single run's labels (what `relabel_consensus=0` gives) and counts it. Its merge loop rescanned all pairs on every merge; it now keeps a best partner per row like the main merge (the full rescan is avoided, but the worst case is not bounded below O(A³): a merge that invalidates many rows' partners rescans each of them). Old vs new C++ on 96 random cases (30–900 pieces, 2–5 voices, centring on/off, consensus on/off, speaker count 0 / k, repeated embeddings): identical labels (90 of them multi-speaker). `relabel_consensus` is off by default. |
| Forced joins past the micro cap may merge speakers | held (risk), measured | Counted in the stats JSON (see the next review for the split counters). Quality, worst case (one micro per piece), 4 voices plus a 5th voice that only appears in the last sixth, capped vs uncapped build: N = 3000 / 3500 / 6000 purity 1.000 in both, the 5th voice gets its own label in both, consensus on and off. At N = 6000 the 5th voice appears only after the cap and still gets its own label (its pieces take over the micro clusters they join). Uncapped consensus at 6000: 15.3 s, 343 MB; capped 9.9 s, 140 MB. Synthetic data only; real long recordings not measured. |
| Live relabel occupancy "~3 % constant" | held (claim corrected; numbers superseded, see "Remaining issues") | Measured worst case (whole-tool time incl. parsing and Record, so inflated) without consensus: 2880 / 6000 / 20000 pieces 1.0 / 3.3 / 9.6 s at intervals 30 / 62.5 / 208 s = 3.3 / 5.3 / 4.6 %. With consensus the interval now grows 3× as fast past 2880 pieces: 6000 / 20000 pieces 9.9 / 25.5 s at 187 / 625 s = 5.3 / 4.1 % (before: 15.8 / 12.3 %). Sessions under 2880 pieces are unchanged. |
| Boundary tests | held | Parity tool `relabel` takes optional consensus / speaker-count fields; test: 3300 one-micro pieces with consensus off and on, every piece labeled. |
| `EngineStats` size | noted | Offsets kept, size grows; `EngineStats` is not part of the C ABI (stats go out as JSON). |
| CI | not a code result | Jobs never started (no runner). |

### Review of d18db0f (follow-up)

| Point | Verdict | Change |
|---|---|---|
| Consensus fallback re-clusters the base run | held | The base run (dm = dt = 0) is one of the 9 runs; the fallback now reuses its labels, count and k instead of clustering again (same inputs, same result). |
| `relabel_micro_forced` missed consensus re-clusterings | held | Split: `relabel_record_forced` (pieces joined below the micro threshold when recorded), `relabel_consensus_candidate_forced` (the same while building the consensus candidate runs at the stepped thresholds: per relabel and per threshold, also when the relabel then falls back, so not the count applied to the output), `relabel_consensus_skipped`. |
| Best-partner merge is not a worst-case bound | held (wording) | Corrected above: it avoids the per-merge full rescan; the worst case stays O(A³) / O(m³). Measured near the cap below. |
| Worker hold time | noted | Averages hide it: one relabel holds the finalization worker for its whole run (those were whole-tool times; RelabelAuto alone, after the "Remaining issues" speed-up: 0.81 s without, 9.5 s with consensus at 20000 pieces). Kept on the worker, see "Remaining issues". |
| Real recordings, Windows 8 GB | not done here | Synthetic embeddings only; no target hardware in this container. |

### Review of 19d2855 (follow-up)

| Point | Verdict | Change |
|---|---|---|
| `relabel_consensus_forced` reads as applied joins | held | Renamed `relabel_consensus_candidate_forced`; header and doc say it counts candidate-run joins (per relabel, per stepped threshold, also on fallback). |
| `EngineStats` comment on the wrong field | held | Fixed: each relabel counter has its own comment, `pool_asr_threads` its own. |
| No tests for the fallback / counters | held | Parity tool `relabel ... stats` prints the counters. Tests: 3072 one-micro pieces → no forced join; 3080 → 1..8; 3300 → more, ≤ 228 (a piece close enough to a micro joins it normally, uncounted); under the cap all counters 0; 3500 pieces in pairs at cosine 0.72 (the consensus runs disagree on every pair: more atoms than the cap) → consensus skipped once and the labels equal the consensus-off labels (the reused base run is the single run). Random pieces alone never reach the atom cap (the runs agree), so the fallback is rare in practice. Reset clears the three counters with `micro_` (diarization.cpp); not unit-tested (the unit test binary does not link the diarizer). |

## Remaining issues (relabel worker hold, Reset counters)

| Item | Status | Detail |
|---|---|---|
| Earlier relabel times | corrected | The 9.6 s / 25.5 s (20000 pieces) and "~1 s at 2880" figures were `asr_parity_tool` wall times, dominated by text parsing and `Record`. Timing RelabelAuto alone (`relabel ... time`, stderr `relabel_sec`) before this change: 0.75 s / 13.7 s at 20000 pieces (consensus off / on). |
| Consensus speed | done | The 3 merge thresholds of one micro set now share one B matrix (filled 3× instead of 9×), and `micro_at` keeps each micro's norm instead of re-summing it per piece. Labels bit-identical to the previous build on 160 random cases (consensus 0/1, speaker count 0/k, centring, ties, short pieces). RelabelAuto, worst case: 2880 / 6000 / 20000 pieces = 0.37 / 0.92 / 0.81 s off, 2.5 / 4.5 / 9.5 s on (was 13.7 s at 20000). Peak memory with consensus ~144 MB at the 3072-micro cap (was ~72 MB). |
| Worker hold (relabel on the finalization worker) | optimized, kept synchronous | Moving it off the worker (snapshot → background relabel → apply) was weighed and rejected: the result must be applied to the live prototypes and history ids, which the worker keeps changing meanwhile, so an async relabel needs a reconcile step (pieces added during the run, ids renamed by the live path) with its own nondeterminism; output would no longer be reproducible for the same input (golden gate). Cost is now bounded instead: without consensus the micro cap holds it under ~1 s at any length, so its interval is back to plain `live_relabel_sec` (fresher labels; ≤ ~3 % of the worker). With consensus the interval still grows `3 × history/2880` past 2880 pieces: 2.5 s / 30 s at 2880, 4.5 s / 187 s, 9.5 s / 625 s (≤ ~2.5 % past 2880). A final may still wait up to that one run. |
| Reset counter test | done | `asr_parity_tool relabel ... stats_reset` resets the clusterer after a run that set `consensus_skipped`; the test checks all three counters read 0. |
| Real recordings, Windows 8 GB, CI | not doable here | No real multi-speaker recordings or Windows machine in this container, and CI runners do not start; to be run on the target machine. |


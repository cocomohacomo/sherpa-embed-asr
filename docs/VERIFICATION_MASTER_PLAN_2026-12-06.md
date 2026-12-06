# sherpa-embed-asr 検証マスター計画

> **この文書が現在の唯一の正本です。** 過去の実行ログ・旧優先順位は [詳細履歴アーカイブ](./VERIFICATION_HISTORY_2026-12-06.md) を参照してください。履歴アーカイブと本書の記述が食い違う場合、対象 HEAD と日付が新しい本書の「現在の判定」を優先します。

## 0. 管理情報

| 項目 | 値 |
|---|---|
| Repository | `cocomohacomo/sherpa-embed-asr` |
| 作業ブランチ | `refactor/verification-stage4-6` |
| 基準ブランチ | `main` |
| 検証対象コード HEAD | `8eec02e37ce9e7bced0dee8b52c2f0fc7d64af4a` |
| 台帳更新前 HEAD | `665134343cf047581ae2cd64440aa1470e233009` |
| 更新日 | 2026-12-06 |
| 全体状態 | **検証継続中。Gate A–E CLOSED。main merge / PR 作成なし。** |

### この計画の目的

コードレビューで見つかったリスクを、再現可能な検証・修正・回帰テストへ変換する。Claudeが次の作業を安全に引き継げるよう、各タスクの根拠・変更範囲・完了条件を明確にする。

### 判定原則

- テストコードの追加、ビルド成功、CI workflow の起動だけでは PASS にしない。
- PASS は **対象コード SHA + 実行コマンドまたは CI URL + テスト名 + exit code + 結果** が揃った場合のみ付与する。
- job の steps が空、ログが存在しない、runner が開始していない場合は **CI BLOCKED / tests NOT RUN**。コード FAIL と混同しない。
- 古い HEAD の成功結果を新しい HEAD の結果として転用しない。
- 「ソース確認済み」は実行済みテストを意味しない。コードパス上のリスクと実害再現も区別する。
- 修正は最小範囲で行い、既存 API / ABI / データ形式との互換性を壊さない。
- main へのマージ、PR 作成、リリースは本計画の対象外。明示指示があるまで実施しない。

## 1. ステータス定義

| Status | 意味 | PASSに必要な証拠 |
|---|---|---|
| `PASS` | 対象条件の検証成功 | 対象 SHA、実行証跡、exit 0、期待値 |
| `FAIL` | 期待値不一致を実行で確認 | 再現条件、ログ、exit code |
| `BLOCKED` | 環境・runner・依存要因で実行不能 | workflow/job 状態、未実行範囲 |
| `PARTIAL` | 一部条件・一部範囲のみ確認 | 確認済み範囲と未確認範囲 |
| `NOT RUN` | 未実行 | 実行証拠なし |
| `OPEN` | 調査・設計・実装が未完了 | 次の具体的アクションを記載 |

**重要:** テスト追加済みは `IMPLEMENTED / NOT RUN`、静的レビューで問題経路を確認した場合は `SOURCE CONFIRMED / RUNTIME NOT RUN` と記載する。

## 2. 現在の全体状況

### 2.1 最新コード HEAD のCI

対象コード: `8eec02e37ce9e7bced0dee8b52c2f0fc7d64af4a`

| Workflow | Run | Job | 観測結果 | 判定 |
|---|---|---|---|---|
| Stage 4–6 | [#140](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47650022376) | fault-injection | job steps が空 | **BLOCKED / NOT RUN** |
| Windows input boundary | [#69](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47650022339) | windows-x64 | job steps が空 | **BLOCKED / NOT RUN** |
| smoke | [#746](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47650022272) | cmake-abi-shell | job steps が空 | **BLOCKED / NOT RUN** |

- 3 run の workflow/job record は取得済み。全 job の step 配列は空で、checkout / build / CTest / Python test の開始証跡がない。
- combined commit status は空。
- したがって、この HEAD のテスト結果は **CI BLOCKED、C++ / Python tests NOT RUN**。コード FAIL とは判定しない。
- 以前の HEAD で成功した Stage 4/5 fault injection や VoiceprintDb multi-process test は、限定された過去の証拠としてのみ保持する。現在 HEAD の PASS には転用しない。

### 2.2 ステージ別サマリー

| Stage | 領域 | 現在判定 | 確認済み | 未完了 |
|---|---|---|---|---|
| 0 | Build / ABI / 配布境界 | PARTIAL | Linux / Windows の過去 build 記録あり | 現 HEAD clean build、ABI / 配布物マトリクス |
| 1 | 入力境界 / 音声デコード | PARTIAL | WAV truncation、RIFF extent、odd-byte / fragmented PCM の修正・テスト追加 | 現 HEAD 実行、Windows DLL loader / codec境界 |
| 2 | Resampler / 時間軸 | PARTIAL | FIR delay / flush tail / irregular chunk parity の修正・テスト追加 | 長時間 drift、全rate parity、現 HEAD 実行 |
| 3 | Transcriber / Python lifecycle | PARTIAL | invalid rate、finish cleanup、close terminal、fragment carry 等のテスト追加 | model-backed lifecycle、複数thread、現 HEAD 実行 |
| 4 | VAD / Queue / Session fault injection | PARTIAL | 過去CIで限定 fault injection 8件成功 | 現 HEAD 再実行、全 interleaving / soak |
| 5 | Decode / finalization / sanitizer | PARTIAL | 過去CIで限定 fault injection 成功 | ASan / UBSan / TSan、全競合・soak |
| 6 | Diarization / VoiceprintDb | PARTIAL | 過去CIで multi-process 2-writer 20/20 成功 | 現 HEAD 再実行、threaded writers、lock timeout、migration crash |
| 7 | Transcript / text / export | PARTIAL | Python/native parity、golden fixture、split境界・late-event isolation のテスト追加 | 現 HEAD 実行、large transcript性能・RSS |
| 8 | Archive / persistence / restore | PARTIAL。S8-03は最優先 | hostile decoder、v1 golden、unknown version、SessionAudio overflow のテスト追加。44 test definitions / 0 uncalled の静的配線監査 | 全テスト実行、Engine restore transaction、write/fsync/rename fault injection、crash durability |
| 9 | Evaluation / performance | PARTIAL | 過去にqueue単体benchmark測定あり | 現行条件での再測定、ASR全経路RTF、target Windows実機 |

過去の Stage 4–6 / Stage 7 / Stage 8 詳細証跡は [履歴アーカイブ](./VERIFICATION_HISTORY_2026-12-06.md) を参照。

## 3. Claude向け作業指示

### 3.1 必須の進め方

1. 作業開始時に branch、HEAD、対象ファイル、関連テストを確認する。
2. 下記タスクの「根拠」を実ソースで再確認し、現 HEAD との差分を確認する。
3. 先に再現テストまたは model-free test seam を設計する。再現前に大規模な設計変更をしない。
4. production API にテスト用 failpoint を追加しない。必要なら internal interface / test-only compile guard を使う。
5. 失敗ケースだけでなく、正常系・既存データ保持・関連回帰を含める。
6. テストを実行できない場合、テスト追加と実行結果を分離し、NOT RUN / BLOCKED のままにする。
7. 修正後は変更ファイル、差分、テストコマンド、実行ログ、未解決リスクを報告する。
8. タスク完了時にこの台帳の「現在の判定」「実行履歴」「次のタスク」を更新する。

### 3.2 禁止事項

- CI steps が空の run を成功・失敗したコードテストとして報告しない。
- 旧 HEAD の PASS を現 HEAD に付け替えない。
- 仕様にない動作を暗黙に追加しない。
- test seam を公開 C API / ABI に露出させない。
- restore transaction の問題を、再現なしに「データ損失発生」と表現しない。
- Gate A–E が閉じている間に main merge / PR / release を行わない。

## 4. 最優先タスク

### P0 / S8-03: Session Import の全体トランザクション境界を検証・修正

**状態:** `SOURCE CONFIRMED / RUNTIME REPRODUCTION NOT RUN / OPEN`

**対象ファイル**
- `src/session_archive.cpp`
- `src/voiceprint.cpp`
- `src/archive.cpp`
- `src/session_audio.cpp`
- `tests/cpp/unit_tests.cpp`

**根拠 (現コードの静的追跡)**
1. `Engine::ImportSession` は archive decode と transcript / audio の probe を先に行う。
2. その後、`Drain()` / `WorkLock()` を経て diarizer、transcript、audio、session time axis 等を更新する。
3. 最後に `ApplySettings(..., true)` を呼び、voiceprint import を行う。
4. `ProbeVoiceprintBytes` は一時 store への parse が中心で、実際の backing store lock / persistence failure を事前に検証しない。
5. `ImportVoiceprintBytes` は backing store が lock 中の場合、または save が失敗した場合に失敗し得る。voiceprint 自身は rollback するが、先に変更された他の Session component を `ImportSession` が一括 rollback する構造は確認できていない。

**問題の意味**
- valid voiceprint bytes が preflight を通過した後、実適用時に失敗すると、Session の一部 component だけが新 archive の状態になる可能性がある。
- これはコードパス上の transaction gap。実行時再現は未実施であり、実データ損失が発生したと断定しない。

**再現条件**
- valid archive に transcript / audio / diarizer state / `voiceprints.oed` を含める。
- 既存 Engine に識別可能な旧 transcript / audio / time axis を設定する。
- voiceprint backing store を lock した状態で `ImportSession` を実行する。
- voiceprint preflight が成功し、実 import が失敗することを確認する。

**期待動作**
- import 全体が失敗する場合、transcript / audio / diarizer / time axis / related session state / voiceprint state が全て import 前の状態に保たれる。
- または、全 component の apply が失敗不能な staged state に完了してから単一 commit する。
- 部分適用を仕様として許容する設計に変更する場合は、API契約・戻り値・利用側への影響を明文化し、暗黙の部分成功にしない。

**推奨修正方針**
1. まず Engine を model-free で構築できるか確認する。
2. 可能なら locked voiceprint store を用いた integration test を直接追加する。
3. model / diarizer 依存で難しい場合は、restore の staged data と commit coordinator を internal component に分離する。
4. coordinator は全 preflight / persistence prerequisite が成功するまで live Engine state を変更しない。
5. rollback が必要なら旧 state snapshot の所有権・復元失敗時の扱いを定義し、no-throw swap 等で commit point を一箇所に集約する。
6. test-only fault seam は internal interface または test target 限定で実装する。production C API には追加しない。

**必須テスト**
- valid voiceprint: probe success + import success。
- locked backing store: probe success + apply failure。
- persistence failure: apply failure。
- いずれの失敗でも旧 transcript / audio bytes / diarizer state / time axis / voiceprint bytes が不変。
- 成功時は全 component が新 archive に一致。
- voiceprint entry が無い archive、空 entry、既存 archive 互換。

**完了条件**
- [ ] 最小再現テストが追加され、実行される。
- [ ] 失敗時の全 component 不変を assertion で確認。
- [ ] 成功時の全 component commit を確認。
- [ ] production API / ABI に test-only hook が露出していない。
- [ ] 対象 CI または local build / CTest の実行証跡がある。
- [ ] 本書の判定を SOURCE CONFIRMED から PASS / FAIL / BLOCKED に更新。

### P1 / S8-04: Atomic file write の失敗注入と durability 境界

**状態:** `IMPLEMENTED PARTIAL / RUNTIME NOT RUN`

**対象**
- `WritePrivateFileAtomic` の実装箇所
- `tests/cpp/unit_tests.cpp`

**既知の実装**
- POSIX: unique O_EXCL temp、file fsync、close、rename、failure時 temp unlink。
- Windows: unique CREATE_NEW temp、FlushFileBuffers、MoveFileEx(REPLACE_EXISTING | WRITE_THROUGH)、bounded retry、cleanup。
- POSIX directory fsync は未実装。rename metadata の power-loss durability は保証済みと扱わない。

**既存テスト**
- replace failure 時に既存 destination が維持され、temporary file が cleanup される既存テストあり。
- これは write / fsync / close の途中失敗を網羅しない。

**修正・検証方針**
1. file write、file fsync / FlushFileBuffers、close、rename / MoveFileEx の各 failure point を列挙。
2. OS依存処理を internal operations interface に薄く分離し、test target からだけ failure を注入する。
3. 各 failure で old destination の bytes が維持されること、temp が残らないこと、handle / fd が閉じられることを検証。
4. POSIX directory fsync を採用するか判断し、採用する場合は rename 後の directory open/fsync failure semantics を定義。
5. Windows sharing violation / access denied retry は error code 別に扱い、無条件 retry や長時間 blocking を避ける。

**必須テスト**
- write partial failure
- file flush failure
- close failure（注入可能な境界に限る）
- replace failure
- 既存 destination 有 / 無の両ケース
- temporary file cleanup / handle cleanup
- 同時 writer regression

**完了条件**
- [ ] 失敗点ごとに old destination 保持を確認。
- [ ] temporary file / fd / handle の cleanup を確認。
- [ ] Windows と POSIX を別々に実行。
- [ ] power-loss durability の保証範囲を文書化。
- [ ] 実行証跡を記録。

### P2 / S7-07: 大量 Transcript の性能・メモリ測定

**状態:** `NOT RUN`

**目的**
- JSON / SRT / VTT / TXT export のスケーリング、peak RSS、極端な長文・大量segmentでの処理時間を測定する。

**計測設計**
- 入力規模: 1k / 10k / 100k segments。上限・実運用規模に合わせて調整可。
- 形式: JSON / SRT / VTT / TXT。
- 計測: wall time、peak RSS、出力 bytes、segment count、失敗有無。
- 条件: release build、OS / CPU / compiler / build type、warm-up、反復回数を記録。
- correctness: benchmark前に golden / round-trip / output invariants を検証する。
- benchmark自体を通常 unit test の flaky timing gate にしない。別 job / opt-in target とする。

**完了条件**
- [ ] benchmark target / script を追加。
- [ ] 全4形式で各入力規模を測定。
- [ ] 結果を機械可読 CSV / JSON として保存。
- [ ] baseline を作成し、次回比較可能にする。

### P3 / CI runner 復旧・現 HEAD 全回帰

**状態:** `BLOCKED / NOT RUN`

**現象**
- HEAD `8eec02e` に対する #140 / #69 / #746 は job steps が空。
- checkout / build / tests の実行証跡がない。

**対応**
1. workflow YAML と runner / concurrency / permission / queue 設定を確認する。
2. failure conclusion だけでコード不具合と判断せず、job creation / runner assignment / logs のどこで止まるか特定。
3. runner が step を開始した後に smoke、Windows boundary、Stage 4–6 を再実行。
4. 必ず最新コード SHA と run head_sha を照合する。

**完了条件**
- [ ] job steps が生成される。
- [ ] checkout / build / CTest / Python test のログを取得。
- [ ] run head_sha が対象コード SHA と一致。
- [ ] 失敗があれば再現可能な test failure と環境 failure に分離。

## 5. Stage別の残作業チェックリスト

チェック項目は検証範囲の索引。チェックを付けるのは対象 HEAD で実行証跡を得た後のみ。

### Stage 0: Build / ABI / Distribution
- [ ] Linux x86_64 clean build
- [ ] Windows x64 clean build
- [ ] Debug / Release
- [ ] Sherpa enabled / disabled
- [ ] C API symbol / ABI compatibility
- [ ] standalone C / C++ header include
- [ ] runtime loader / DLL search path / shared-library dependencies
- [ ] distributable contains no development-only artifacts

### Stage 1: Input / Audio Decode
- [ ] PCM16 / PCM24 / PCM32 / Float32; mono / stereo / multichannel
- [ ] 8 / 16 / 22.05 / 44.1 / 48 kHz
- [ ] malformed header / truncated frame / empty file / huge declared extent
- [ ] unsupported codec / container returns explicit error
- [ ] missing / wrong-version shared library fails safely
- [ ] failure preserves output buffers and Session state
- [ ] repeated calls show no leak or stale state
- [ ] Windows DLL directory handle lifetime and actual loader behavior

### Stage 2: Resampler / Time Axis
- [ ] batch vs randomized chunk parity
- [ ] one-sample / short-block / boundary sizes
- [ ] FIR group delay and flush tail
- [ ] no missing or duplicate output at start / end
- [ ] long-duration sample count and timestamp drift
- [ ] discontinuity / reset / resume behavior

### Stage 3: Transcriber / Python Lifecycle
- [ ] create → push → finalize → close
- [ ] partial initialization cleanup
- [ ] duplicate / out-of-order push, finalize, close
- [ ] post-close API contract
- [ ] Python/native exception and return-value parity
- [ ] GC / context manager / explicit close
- [ ] independent multiple instances
- [ ] callback / worker exception propagation

### Stage 4: VAD / Queue / Session
- [ ] empty / short / long / silent / continuous audio
- [ ] segmentation min / max / overlap / padding
- [ ] PCM capacity / overflow / ownership
- [ ] Queue Stop × Submit interleavings
- [ ] blocked Submit unblocks during Stop
- [ ] worker exception / restart / backpressure
- [ ] Session finalize × push / close races
- [ ] malformed session manifest and failure atomicity

### Stage 5: Decode / Finalization / Sanitizers
- [ ] decode empty / silence / extreme duration
- [ ] exception / cancellation / finalize races
- [ ] multiple producers / consumers and ordering
- [ ] ASan + UBSan
- [ ] TSan for Queue / Session / shared state
- [ ] long-running soak and worker join / cleanup
- [ ] sanitizer skips are not counted as PASS

### Stage 6: Diarization / VoiceprintDb
- [ ] diarization empty / overlapping / invalid intervals
- [ ] speaker register / update / delete / remap
- [ ] same-process multithreaded writers
- [ ] multi-process concurrent readers / writers
- [ ] lock timeout / abnormal process exit recovery
- [ ] migration does not overwrite newer concurrent state
- [ ] encrypted store torn-write recovery
- [ ] migration interruption / restart / old-version compatibility
- [ ] lock / temp / journal cleanup

### Stage 7: Transcript / Export
- [ ] punctuation / normalization / correction boundaries
- [ ] chunk merge / split no text loss or duplication
- [ ] speaker / timestamp preservation
- [ ] finalized transcript update / late-event isolation
- [ ] UTF-8 / newline / escaping for JSON / SRT / VTT / TXT
- [ ] dictionary / hotword / homophone limits and failures
- [ ] large transcript time / peak RSS

### Stage 8: Archive / Persistence / Restore
- [ ] save → load round-trip
- [ ] missing / mistyped / out-of-range manifest fields
- [ ] hostile entry name / count / payload length
- [ ] truncated payload / duplicate entry / trailing bytes
- [ ] path traversal / slash / backslash / control byte
- [ ] oversized payload allocation guard
- [ ] checksum / encryption / wrong-key rejection
- [ ] **full Engine restore atomicity (P0)**
- [ ] write / flush / close / replace failure atomicity
- [ ] crash recovery / temp orphan / directory durability
- [ ] v1 compatibility and future-version rejection

### Stage 9: Evaluation / Performance
- [ ] queue throughput / latency / dwell / max inflight
- [ ] allocation count / allocated bytes / memcpy bytes
- [ ] Submit mutex wait vs capacity wait
- [ ] ASR decode RTF by model / duration / thread count
- [ ] VAD / diarization / text postprocess isolated RTF
- [ ] duplicate inference / cache hit / redundant decode
- [ ] peak RSS / steady RSS / memory growth soak
- [ ] p50 / p95 / p99 with warm-up / repeat conditions
- [ ] target Windows PC measurement
- [ ] baseline and regression gate

## 6. 完了ゲート

| Gate | 必須条件 | 現在 |
|---|---|---|
| A: Input / Build | Stage 0–3 の必須項目が対象環境で PASS | **CLOSED** |
| B: Lifecycle / Concurrency | Stage 4–6 の queue / session / voiceprint / sanitizer が PASS | **CLOSED** |
| C: Persistence | Stage 8 corruption / compatibility / restore atomicity が PASS | **CLOSED** |
| D: Performance | Stage 9 ASR全経路・実機性能・regression gate が PASS | **CLOSED** |
| E: Integration | 全Stage統合テスト、CI green、未解決FAILなし | **CLOSED** |

Gate は必須項目がすべて PASS するまで開けない。skip、unsupported、NOT RUN、BLOCKED、PARTIAL は PASS の代用にならない。

## 7. 最新実行記録（現在の判定に影響するもの）

### 2026-12-06 / Code HEAD `8eec02e` / Stage 8 test wiring audit

**変更**
- `TestArchiveDecodeHostileNamesAndAtomicity` が追加されていたが `main()` から呼ばれていないことを発見。
- commit `8eec02e37ce9e7bced0dee8b52c2f0fc7d64af4a` で test runner に接続。
- 44個の `static void Test...` 定義に対し、`main()` 未呼び出しは 0 個。これは静的な配線監査であり、コンパイル / 実行成功ではない。
- 既存 `TestAtomicWritePreservesDestinationOnReplaceFailure` が destination 保持と temp cleanup をカバーしているため、重複テストは削除。

**追加済みだが未実行のテスト**
- Archive hostile entry names: path traversal、slash、backslash、control byte、empty、65-byte name
- duplicate entry、UINT32_MAX count、truncated name / payload、trailing byte
- decode failure 時の caller sentinel output 保持
- Archive v1 byte-exact golden fixture、decode round-trip、version 2 rejection
- SessionAudio truncated payload、INT64_MAX overflow、negative start の reject + prior state 保持

**CI**
- Stage 4–6 [#140](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47650022376): steps empty
- Windows [#69](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47650022339): steps empty
- smoke [#746](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47650022272): steps empty
- 判定: CI BLOCKED / C++・Python tests NOT RUN

### 2026-12-06 / Stage 8 SessionAudio range validation

- source commit `0267dcc6e8572a04a01a0ae29bd7bf7a601c2152`: `SessionAudio::LoadBytes` の hostile span start / sample count の加算前に負数と `INT64_MAX - start` overflow を検証。
- test commit `10462266a96a30a844f1b5e5c2499ebcd4a6e5a0`: truncated bytes、INT64_MAX + 1 sample、negative start を拒否し、既存 `SaveBytes()` が不変であることを検証するテストを追加。
- 判定: 実装・テスト追加済み。実行未確認。

### 2026-12-06 / Stage 8 Archive decoder and compatibility

- commit `5d2d8f2dfc1a350c6e534ec2882c9c5ac9741583`: hostile entry decoder matrix を追加。
- commit `4a62dfcb3f069545711af6be1f3cf8cc376ce2d6`: v1 golden bytes、unknown version rejection を追加。
- commit `8eec02e37ce9e7bced0dee8b52c2f0fc7d64af4a`: archive test runner wiring を修正。
- 判定: source-level implementation / wiring confirmed。compile / CTest NOT RUN。

### 2026-12-06 / Stage 8 Engine::ImportSession source review

- `ProbeVoiceprintBytes` は一時 store parse を行うが、実適用の backing-store lock / persistence failure を同等に保証しない。
- `ImportSession` は transcript / audio / diarizer / session axis 等を更新した後で `ApplySettings(..., true)` により voiceprint import を行う。
- `ImportVoiceprintBytes` は locked backing store または save failure で失敗し得る。voiceprint 内部 rollback は他の Session component を rollback しない。
- 判定: **source-level transaction gap confirmed / runtime reproduction NOT RUN**。実害・データ損失の発生は確認していない。
- 次: P0 / S8-03 を実施。

## 8. 次に実行する作業順

1. **P0 S8-03:** locked voiceprint store を使った restore transaction の最小再現テスト。難しければ internal staged-commit coordinator を抽出。
2. **P1 S8-04:** write / flush / close / replace の failure injection と old destination / temp cleanup 検証。
3. **P2 S7-07:** 1k / 10k / 100k transcript の4形式 export time / peak RSS benchmark。
4. **P3 CI:** runner が step を開始する原因を調査し、現 HEAD を smoke / Windows / Stage 4–6 で再検証。
5. その後、Stage 0–6 の未完 matrix、Stage 9 ASR全経路 RTF / target Windows PC measurement に戻る。

各作業完了時は、対象 SHA・実行証跡・結果を追記し、優先順位とステージ表を同じ commit で更新する。

## 9. 参照資料

- [段階別詳細コードレビュー](./STAGED_DEEP_CODE_REVIEW_2026-12-06.md)
- [再現テスト結果](./REVIEW_REPRO_TEST_RESULTS_2026-12-06.md)
- [機能別レビュー](./FEATURE_LEVEL_REVIEW_2026-12-06.md)
- [Fault Injection report](./FAULT_INJECTION_REPORT_2026-12-06.md)
- [旧詳細実行履歴](./VERIFICATION_HISTORY_2026-12-06.md)

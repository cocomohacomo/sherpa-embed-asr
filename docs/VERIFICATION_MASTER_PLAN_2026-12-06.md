# sherpa-embed-asr 段階別検証マスター台帳

- 作成日: 2026-12-06
- 対象リポジトリ: `cocomohacomo/sherpa-embed-asr`
- 作業ブランチ: `refactor/verification-stage4-6`
- 検証対象コード HEAD: `8eec02e37ce9e7bced0dee8b52c2f0fc7d64af4a` (Stage 8 archive hostile-entry tests wired into C++ unit runner; not run)
- 直近台帳更新: `36f5538c2686195bb6b6e6babfaa19f69dd63343`
- 台帳更新 HEAD: `5143fc0f3fe8627c4c8e75fffb5dabb460c180a9` (model-free export parity検証結果を記録した台帳commit)
- 台帳更新 HEAD: `0e2be143111caad31b8573a8d1b84396555833db` (直近のStage 8検証記録commit)
- 台帳更新 HEAD: `f23996ba04818ae2d815493f57366fa5289116b0` (今回の検証結果を反映する前の台帳HEAD)
- 台帳更新前 blob: `c6787144cc3c1cb836e293ba2737338a488c77ce`
- 基準ブランチ: `main` (`32a70e5159d187fe3f30bd80ac2e0b53b51c3d19`)
- 状態: **検証継続中。main へのマージおよび PR 作成は未実施。**
- 直近コード変更: `4a62dfcb3f069545711af6be1f3cf8cc376ce2d6` (archive v1 golden, unknown version, atomic replace failure cleanup tests)

この文書は、段階別レビューと再現テストの要求を一元管理する実行台帳である。テストコードの存在、CI ステップの成功、実機での再現確認を混同しない。実行結果は証跡を伴って更新する。

## 1. 参照したレビュー・検証コミット

| 短縮 SHA | フル SHA | 位置付け |
|---|---|---|
| `d8b7d53` | `d8b7d530d1bb1bcaa707835d55c139cdad71be5d` | 段階別詳細コードレビュー |
| `a5ae15d` | `a5ae15d02f4a303ee8f8caa30d7a571ef176f489` | Stage 1 再現テスト |
| `98cebc7` | `98cebc7f9695550aad4309036114583f61fa8220` | Stage 2 再現テスト |
| `8018d76` | `8018d76449daef3a9b42678617abf56f7c0a29b1` | 全機能レビュー |
| `eb5aa0a` | `eb5aa0a9d8c483277857b062e1caadc8315cc306` | Stage 3 再現テスト |
| `32a70e5` | `32a70e5159d187fe3f30bd80ac2e0b53b51c3d19` | Stage 4 以降の Fault Injection 基準 |

レビュー資料:
- `docs/STAGED_DEEP_CODE_REVIEW_2026-12-06.md`
- `docs/REVIEW_REPRO_TEST_RESULTS_2026-12-06.md`
- `docs/FEATURE_LEVEL_REVIEW_2026-12-06.md`
- `docs/FAULT_INJECTION_REPORT_2026-12-06.md`

## 2. ステータス定義

| ステータス | 意味 |
|---|---|
| `PASS` | 対象 HEAD でテストを実行し、期待値を満たした証跡がある |
| `FAIL` | 再現可能な失敗または期待値との不一致を確認 |
| `BLOCKED` | 環境・依存・実機などの理由で実行不能 |
| `PARTIAL` | 一部条件のみ成功、または対象範囲の一部のみ確認 |
| `NOT RUN` | 未実行。テストコードや仕様書が存在しても未実行扱い |

**PASS の必須証跡:** 対象 SHA、実行コマンドまたは workflow/run URL、テスト名、終了コード、主要な結果。性能 PASS には測定条件・入力・反復回数・統計値も必要。

## 3. 現在の実行状況

### 3.1 最新 CI

検証対象コード HEAD: `fb9428f69ed9c061edd115e695015f363d363e49`

| Workflow | Run | 結果 | 確認事項 |
|---|---:|---|---|
| verification-stage4-6 | [#66](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47585192796) | **PASS** | Stage 4/5 fault injection、queue benchmark build/measure、native core build、VoiceprintDb multi-process build/run成功。20/20 |
| smoke | [#658](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47584165034) | **PASS (旧HEAD)** | CMake build、C++ tests、no-Sherpa contract、Python syntax、393 Python tests（104 skipped）、offline CER成功 |
| smoke | [#672](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47585192771) | **FAIL** | 397 tests中4 errors。全件 `audio_io.read_wav()` の `struct` import漏れ。修正commit `673e5b7`で再実行中 |
| smoke | [#674](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47594623190) | IN PROGRESS | `673e5b7`で修正後の全回帰を実行中 |
| verification-stage4-6 | [#68](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47594623181) | IN PROGRESS | `673e5b7`でStage 4–6を再実行中 |
| verification-stage4-6 | [#75](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47594919514) | **PASS** | HEAD `abf04df`、Stage 4/5 fault injection・Queue benchmark・VoiceprintDb multi-process 20/20成功 |
| smoke | [#681](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47594919559) | **FAIL** | 400 tests / 105 skipped。WAV truncation fixtureが実データ切断になっておらず1 failure。修正 `b4e4999d` |
| windows-input-boundary | [#4](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47594919572) | **FAIL** | Windows x64 Release build成功。C++ unit testの `TestAtomicWriteConcurrent` が失敗。Python境界テストには未到達 |
| smoke | [#682](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47600179899) | **PASS** | 400 tests / 105 skipped、27.841s。binary WAV truncation fixture修正を含む全Linux smoke成功 |
| verification-stage4-6 | [#76](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47600179888) | **PASS** | Stage 4/5 fault injection 8 tests、queue benchmark、native build、VoiceprintDb multi-process 20/20成功 |
| windows-input-boundary | [#5](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47600179933) | **FAIL** | MSVC build成功。CTest `TestAtomicWriteConcurrent`失敗。Windows Python tests未到達 |
| smoke | [#683](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47600195072) | QUEUED | `fb9428f6`でAtomic Write failure診断ログ追加 |
| verification-stage4-6 | [#77](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47600195044) | QUEUED | `fb9428f6`でStage 4–6再実行 |
| windows-input-boundary | [#6](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47600194988) | **FAIL** | 診断で `WritePrivateFileAtomic` のreplace失敗、Win32 error 5 (`ERROR_ACCESS_DENIED`) を確認。Python tests未到達 |
| smoke | [#678](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47594775032) | IN PROGRESS | `02d38c8`でRIFF境界追加テストを含む回帰実行 |
| verification-stage4-6 | [#72](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47594775076) | IN PROGRESS | `02d38c8`でStage 4–6再実行 |
| windows-input-boundary | [#1](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47594775147) | IN PROGRESS | Windows x64 clean build、C++ tests、実DLL directory handle、Python境界テスト |
| smoke | [#676](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47594715309) | IN PROGRESS | `d2aa9b8`でRIFF巨大宣言長・短headerテスト追加後の回帰回帰 |
| verification-stage4-6 | [#70](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47594715323) | IN PROGRESS | `d2aa9b8`でStage 4–6再実行 |

run #49 の fault-injection job は全ステップ成功:
- Stage 4/5 fault injection: PASS (8 tests)
- Stage 6 queue benchmark build/measure: PASS
- native core build: PASS
- VoiceprintDb multi-process test build: PASS
- VoiceprintDb two-writer lost-update test: PASS (20/20)

run #655 のPython test失敗は以下の2件:
- `test_to_float32_formats`: 旧fixtureが奇数byteの末尾を黙って破棄する仕様に依存。fixtureを完全なint16 sampleへ修正。
- `test_odd_byte_chunks_are_carried_across_feed_calls`: carry後のlittle-endian sample期待値が誤り。正しい値 `2 / 32768` に修正。

### 3.2 ステージ別サマリー

| Stage | 領域 | 現在状態 | 根拠・残作業 |
|---|---|---|---|
| 0 | Build / ABI / 配布境界 | PARTIAL | core object build 成功。配布物・ABI・各構成の全マトリクスは未完 |
| 1 | 入力境界 / 音声デコード | PARTIAL | WAV partial/complete-frame truncation、RIFF declared extent、raw int16 odd-byte拒否、fragmented PCM carry、Windows DLL directory handle保持を実装。RIFF declared extent検査を追加。#672で4 errors（全件struct未import）を検出し、`673e5b7`でimport修正。#674再実行中。実Windows loader/codec全境界は未検証。Windows x64 workflow #3が実行中 |
| 2 | Resampler / 時間軸 | PARTIAL | FIR group delay補正・flush tail・irregular chunk parity・TranscriptStore normalized update、finish時のtail push回帰テストを実装。前回CI範囲のテストPASS。全sample rate長時間drift・native time-axis parityは未検証 |
| 3 | Transcriber / Python API lifecycle | PARTIAL | invalid rate、finish failure cleanup、close terminal、fragmented PCM carry、不完全末尾拒否、pending byte時のrate変更拒否、空streamのrate変更、finish時resampler tail送出を追加。model-backed native lifecycleと複数thread API利用は未検証 |
| 4 | VAD / segmentation / PCM buffer / Queue・Session fault injection | PASS (CI 対象範囲) | run #83のStage 4/5 fault injection 8 tests成功。全機能の保証ではない |
| 5 | ASR decode / finalization queue / sanitizer・競合 | PASS (CI 対象範囲) | run #83のStage 4/5 fault injection 8 tests成功。全thread/process条件・長時間soakは未完 |
| 6 | Diarization / speaker identity / VoiceprintDb | PARTIAL | run #75でnative multi-process test 20/20成功。2 writer lost-updateシナリオ確認済み。migration/encryption/lock timeout等は未完 |
| 7 | Text processing / transcript / export | PARTIAL (model-free tests added, execution pending) | Python/native normalized semanticsと4形式golden fixture、句読点/token境界、timestamp不足・punctuation-only prefix・全角空白・shift境界、late-eventによる対象segment isolationを追加。CI steps未開始/ログ取得不能。immutabilityの全契約・large transcriptは未完 |
| 8 | Session archive / persistence / restore | PARTIAL | Stage 4/5 fault injection 内の一部 archive/session 検査は成功。復元原子性・長期互換性は未完 |
| 9 | Evaluation / diagnostics / performance gates | PARTIAL | run #49でqueue benchmark測定済み。ASR全体RTF、重複推論、実機性能は未完 |

## 4. 段階別検証チェックリスト

チェック項目は個別に実行し、結果と証跡を「5. 実行履歴」に追記する。未実行項目を PASS にしない。

### Stage 0: Build / ABI / 配布境界
- [ ] S0-01 Linux x86_64 clean build
- [ ] S0-02 Windows x64 clean build
- [ ] S0-03 Debug / Release build
- [ ] S0-04 Sherpa 有効・無効構成のコンパイル
- [ ] S0-05 公開 C API の symbol / ABI 確認
- [ ] S0-06 ヘッダ単独 include / C と C++ 呼び出し確認
- [ ] S0-07 共有ライブラリ依存・DLL search path・runtime loader 確認
- [ ] S0-08 配布物に不要な開発依存・テストバイナリが混入しないこと

### Stage 1: 入力境界 / 音声デコード
- [ ] S1-01 WAV PCM16 / PCM24 / PCM32 / Float32 の正常入力
- [ ] S1-02 mono / stereo / 多チャンネル入力
- [ ] S1-03 8 / 16 / 22.05 / 44.1 / 48 kHz の入力
- [ ] S1-04 不正ヘッダ、切断、空ファイル、巨大宣言長
- [ ] S1-05 不正 channel / sample rate / block alignment
- [ ] S1-06 非対応 codec / container の明示的エラー
- [ ] S1-07 DLL / shared library 不在・誤バージョン時の安全な失敗
- [ ] S1-08 失敗時に出力バッファ・Session 状態が部分更新されないこと
- [ ] S1-09 同一入力の反復実行でリーク・状態残留がないこと

### Stage 2: Resampler / 時間軸
- [ ] S2-01 同一音声を一括入力・ランダム分割入力し出力同値性を確認
- [ ] S2-02 1 sample / 短ブロック / 境界サイズの処理
- [ ] S2-03 FIR filter delay / group delay の補正値を確認
- [ ] S2-04 先頭・末尾 padding と flush の欠落 / 二重出力確認
- [ ] S2-05 長時間入力で sample count と時刻ドリフトを測定
- [ ] S2-06 chunk timestamp と元音声時間軸の対応確認
- [ ] S2-07 discontinuity / reset / 再開時の状態初期化確認

### Stage 3: Transcriber / Python API lifecycle
- [ ] S3-01 create → push → finalize → close の正常系
- [ ] S3-02 初期化途中の例外・依存不在時の cleanup
- [ ] S3-03 push / finalize / close の重複・順序違反
- [ ] S3-04 close 後 API 呼び出しのエラー契約
- [ ] S3-05 Python wrapper と native API の例外・戻り値整合性
- [ ] S3-06 GC / context manager / 明示 close の資源解放
- [ ] S3-07 複数 Transcriber インスタンスの独立性
- [ ] S3-08 callback / worker exception が呼び出し元へ安全に伝播すること

### Stage 4: VAD / segmentation / PCM buffer / Queue・Session
- [ ] S4-01 VAD 空入力・短入力・長入力・無音・連続音声
- [ ] S4-02 segmentation の最小・最大長、overlap、padding 境界
- [ ] S4-03 PCM buffer の容量境界・overflow・ownership
- [ ] S4-04 Queue Stop と Submit の全 interleaving
- [ ] S4-05 Stop 中の blocked Submit が確実に解除されること
- [ ] S4-06 worker exception 後の queue 状態・再起動
- [ ] S4-07 backpressure / max_pending / producer 多重化
- [ ] S4-08 Session finalize 中の push / close 競合
- [ ] S4-09 Session archive の malformed manifest / 不正値拒否
- [ ] S4-10 失敗時に Session・出力状態が不変であること

### Stage 5: ASR decode / finalization queue / sanitizer
- [ ] S5-01 decode 正常系・空音声・無音・異常長
- [ ] S5-02 decode exception / cancellation / finalize 競合
- [ ] S5-03 queue worker 例外・再起動・drain
- [ ] S5-04 複数 producer / consumer の競合・順序性
- [ ] S5-05 ASan + UBSan で archive / buffer / queue を実行
- [ ] S5-06 TSan で Queue / Session / shared state を実行
- [ ] S5-07 sanitizer 無効化や skip を PASS と誤認しないこと
- [ ] S5-08 長時間 soak test と終了時の worker join / resource cleanup

### Stage 6: Diarization / speaker identity / VoiceprintDb
- [ ] S6-01 diarization 入力境界・空区間・重複区間
- [ ] S6-02 speaker ID の登録・更新・削除・再割当
- [ ] S6-03 VoiceprintDb 同一プロセス複数スレッド更新
- [ ] S6-04 VoiceprintDb 複数プロセス同時 read / write
- [ ] S6-05 FileLock の取得・timeout・異常終了後の回復
- [ ] S6-06 migration 中に別プロセスが更新しても stale snapshot で上書きしないこと
- [ ] S6-07 encrypted store の atomic write / torn write recovery
- [ ] S6-08 migration 中断・再実行・旧版互換性
- [ ] S6-09 lock file / temp file / journal の残留と cleanup
- [ ] S6-10 native multi-process test の exit 0 と競合シナリオ全件 PASS

### Stage 7: Text processing / transcript / export
- [ ] S7-01 punctuation / normalization / correction の境界入力
- [ ] S7-02 chunk merge / split 時の文字欠落・重複
- [ ] S7-03 speaker label と timestamp の保持
- [ ] S7-04 finalize 後の transcript 不変性
- [ ] S7-05 export format ごとの文字コード・改行・escaping
- [ ] S7-06 辞書・hotword・homophone 処理の例外と上限
- [ ] S7-07 大量チャンク・長文でのメモリと処理時間

### Stage 8: Session archive / persistence / restore
- [ ] S8-01 正常 save → load 往復同値性
- [ ] S8-02 manifest 欠落・型違い・範囲外値
- [ ] S8-03 entry count / name / payload length の hostile 値
- [ ] S8-04 truncated payload / duplicate entry / trailing bytes
- [ ] S8-05 path traversal / 不正 entry name
- [ ] S8-06 huge declared payload による過剰確保防止
- [ ] S8-07 checksum / encryption failure 時の拒否
- [ ] S8-08 restore 失敗時に既存 Session を変更しないこと
- [ ] S8-09 atomic replace / crash recovery
- [ ] S8-10 過去バージョン archive の互換性と明示的な非互換エラー

### Stage 9: Evaluation / diagnostics / performance
- [ ] S9-01 queue throughput / latency / dwell time / max inflight
- [ ] S9-02 allocation count / allocated bytes / memcpy bytes
- [ ] S9-03 Submit mutex wait と capacity wait の分離計測
- [ ] S9-04 ASR decode RTF をモデル・音声長・thread 数ごとに測定
- [ ] S9-05 VAD / diarization / text postprocess の個別 RTF
- [ ] S9-06 duplicate inference / cache hit / redundant decode の測定
- [ ] S9-07 peak RSS / steady RSS / memory growth soak test
- [ ] S9-08 p50 / p95 / p99 と warm-up / repeat 条件の明記
- [ ] S9-09 target Windows PC で実機測定
- [ ] S9-10 baseline 比較と性能回帰 gate

## 5. 実行履歴

### 2026-12-06 / Stage 6 native multiprocess verification / commit `19d377a`

| 項目 | 結果 | 証跡 |
|---|---|---|
| Stage 4/5 fault injection | PASS | [verification-stage4-6 #21](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47582299692) step 5 |
| Stage 6 queue benchmark build / measure | PASS | 同 run steps 6–7 |
| sherpa_embed_asr_core build | PASS | 同 run step 8 |
| VoiceprintDb native multiprocess test build | PASS | 同 run step 9 |
| VoiceprintDb two-writer lost-update test | PASS (限定条件) | 同 run step 10、`voiceprint multi-process commits passed: 20/20`、exit 0 |
| workflow fault-injection job | PASS | 同 run、all steps success |

この試験はLinux CI上で、同一DBへ2つの子プロセスが同時にCommitし、両writerのprofileが20ラウンドすべて残ることを確認した。これは基本的なlost-update防止の証拠であり、暗号化migration、lock timeout、異常終了、Windows FileLock、複数read/writeパターン全体のPASSを意味しない。


### 2026-12-06 / Stage 1 RIFF extent regression / commits `5fa028d`–`673e5b7`

| 項目 | 結果 | 内容 |
|---|---|---|
| RIFF declared extent | PARTIAL | RIFF size fieldから宣言ファイル終端を算出し、実ファイルサイズとの不一致を拒否 |
| full-frame truncation | FAIL → 修正済み・再検証中 | #670で検出漏れを確認、#672では`struct` import漏れによる4 errors、`673e5b7`でimport追加 |
| raw int16 odd-byte / fragmented PCM | 実装済み | `to_float32`は単独odd byteを拒否し、`Transcriber.feed`はchunk間fragmentをcarry |
| Windows DLL search lifetime | 実装済み・Windows未検証 | `os.add_dll_directory()` handleをlibrary path単位で保持 |

修正後 smoke: [#674](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47594623190) 実行中。

### 2026-12-05 / GitHub Actions / HEAD ba20050

| 項目 | 結果 | 証跡 |
|---|---|---|
| Stage 4/5 fault injection step | PASS | [verification-stage4-6 #19](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47579148937) step 5 |
| Stage 6 queue benchmark build | PASS | 同 run step 6 |
| Stage 6 queue cost measurement step | PASS | 同 run step 7 |
| `sherpa_embed_asr_core` object build | PASS | 同 run step 8 |
| native VoiceprintDb multi-process test build | PASS | 同 run step 9 |
| native VoiceprintDb multi-process execution | **FAIL** | 同 run step 10、exit code 4 |
| workflow overall | **FAIL** | 同 run |

過去に記録された queue benchmark の参考値（今回の #19 の数値として扱わない）:
- 4,000 jobs / 4 producers / max_pending 64
- throughput: 9,378 jobs/sec
- allocation: 810 calls / 384,824 bytes
- memcpy/memmove: 62 calls / 6,376 bytes
- Submit average: 419 μs
- Submit mutex wait total: 0.487 ms
- capacity wait total: 1.670 sec
- queue dwell average: 7.07 ms、maximum: 15.12 ms
- max inflight: 64

この値は queue 単体の測定値であり、モデル推論 RTF・重複推論・音声全経路の性能を示さない。測定条件と元 workflow を紐付けられるまで参考値として扱う。



### 2026-12-06 / Stage 4–6 verification / HEAD `673e5b7`

| 項目 | 結果 | 証跡 |
|---|---|---|
| Stage 4/5 fault injection | PASS (限定範囲) | [verification-stage4-6 #66](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47585192796)、8 tests |
| Queue benchmark build / measure | PASS | 同 run steps 6–7。4,000 jobs / 4 producers / max_pending 64、9,177.53 jobs/s、Submit avg 429.1 μs、queue dwell avg 7.238 ms / max 21.229 ms |
| Native core build | PASS | 同 run step 8 |
| VoiceprintDb multiprocess build / run | PASS (限定範囲) | 同 run steps 9–10、two-writer lost-update 20/20 |
| smoke #672 | FAIL | [run #672](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47585192771)、397 tests / 104 skipped、4 errors。全件 `NameError: struct is not defined`。4 tests: PCM8/24/32、stereo roundtrip、truncated WAV、journal recovery |
| import fix | IMPLEMENTED | commit [673e5b7](https://github.com/cocomohacomo/sherpa-embed-asr/commit/673e5b7efe69549faa59538635185506d6fd04c3)、`import struct`追加 |
| post-fix smoke / Stage 4–6 | IN PROGRESS | [smoke #674](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47594623190)、[verification #68](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47594623181) |

#66のQueue値はqueue harnessの値であり、ASR decode RTF・重複推論・音声全経路性能の証拠ではない。VoiceprintDbの20/20はLinux CI上のtwo-writer lost-updateシナリオに限定され、migration/encryption/lock timeout/crash recoveryやWindows FileLockを含まない。



### 2026-12-06 / Stage 1 extended boundary + Windows verification started / HEAD `02d38c8`

| 項目 | 結果 | 内容 |
|---|---|---|
| RIFF oversized declared length | TEST ADDED / CI待ち | `0xffffffff`宣言長が実ファイルサイズを超える場合の拒否を検証 |
| WAV short header | TEST ADDED / CI待ち | 12 bytes未満のヘッダーをwave parser前に拒否することを検証 |
| Windows real DLL directory handle | TEST ADDED / CI待ち | Windows上で実`os.add_dll_directory`を呼び、CDLL失敗後もhandleがmodule mapに保持されることを検証。Linuxではskip |
| Windows x64 workflow | ADDED / IN PROGRESS | [windows-input-boundary #3](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47594822089)。MSVC x64 configure/build、C++ tests、Python input-boundary/audio tests |
| smoke / Stage 4–6 | IN PROGRESS | [smoke #680](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47594822191)、[verification #74](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47594822132) |

テストコードの追加は実行PASSを意味しない。Windows build、DLL APIの実動作、Pythonテストはworkflow完了後に個別判定する。



### 2026-12-06 / CI result review and next verification / HEAD `fb9428f`

| 対象 | 結果 | 詳細 |
|---|---|---|
| Stage 4–6 | PASS (限定範囲) | [verification #75](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47594919514)。Fault Injection 8 tests、Queue benchmark、native core build、VoiceprintDb 2-process lost-update 20/20 |
| Linux smoke #681 | FAIL → fixture修正 | [run #681](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47594919559)。400 tests / 105 skipped、1 failure。`test_truncated_wav_frame_is_rejected`のfixtureが `b"\\\\x01..."` として格納され、意図したraw PCM bytesではなかった。commit `b4e4999d`でbinary bytesへ修正 |
| Windows #4 | FAIL | [run #4](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47594919572)。MSVC x64 Release build成功。CTestの`TestAtomicWriteConcurrent`で100 concurrent writes中の`WritePrivateFileAtomic`失敗。原因未確定、診断ログを`fb9428f`で追加 |
| Windows DLL / Python | NOT REACHED | #4はC++ test失敗で停止。`os.add_dll_directory`実APIとPython input-boundary testsは未実行 |
| 修正後run | IN PROGRESS | [smoke #682](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47600179899)、[verification #76](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47600179888)、[Windows #5](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47600179933)。診断付き[Windows #6](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47600194988) queued |

Windows atomic-write failureは原因確定まで修正扱いにしない。Windows error codeを診断ログから採取し、atomic replace実装またはテスト競合条件を修正する。Linux WAV fixture修正はCI結果待ち。

## 6. 完了ゲート

| Gate | 条件 | 現在 |
|---|---|---|
| A: Input / Build | Stage 0–3 の必須項目 PASS | CLOSED |
| B: Lifecycle / Concurrency | Stage 4–6 の Queue・Session・Voiceprint・sanitizer PASS | CLOSED |
| C: Persistence | Stage 8 の corruption / atomic restore / compatibility PASS | CLOSED |
| D: Performance | Stage 9 の ASR 全経路・実機性能・回帰 gate PASS | CLOSED |
| E: Integration | 全 Stage の統合テスト、CI green、未解決 FAIL なし | CLOSED |

Gate は担当ステージの全必須項目が PASS になるまで開けない。テストが未実行、skip、unsupported、環境不足の場合は PASS としない。

## 7. 運用ルール

1. 検証前に対象 branch と HEAD SHA を記録する。
2. テストコードを追加しただけではステータスを変更しない。
3. 各実行後、項目単位で PASS / FAIL / BLOCKED / PARTIAL / NOT RUN を更新する。
4. FAIL は最小再現条件、ログ、終了コード、原因仮説、修正 commit を記録する。
5. 修正後は失敗ケースだけでなく、関連する回帰テストを再実行する。
6. CI の workflow success と実機検証を分けて記録する。
7. 性能値は測定環境・CPU・OS・build type・model・thread 数・入力長・反復数を必ず添える。
8. Stage 6 native multi-process VoiceprintDb の exit 4 を解消するまで Stage 6 と Gate B/E を閉じたままにする。
9. main へのマージ・PR 作成は、全ゲートの確認とユーザーの明示指示があるまで行わない。

## 8. 次の優先作業

1. Windows atomic replace bounded retry修正（HEAD `63fa22f`）のCI結果を確認し、atomic race testの成功・失敗と再現率を確定する。
2. Stage 1 WAV境界の追加検証: RIFF/RF64/W64差異、trailing bytes、JUNK/LIST chunk、odd data size、fmt/data chunk順序をテストする。
3. Windows C++ unit testsを通過させた後、実`os.add_dll_directory` handle lifetimeとPython input-boundary/audio I/O testsを実行する。
4. Stage 2/3の長時間sample-time drift、rate transition、native/model-backed lifecycle、複数thread API利用を検証する。
5. Stage 6のthreaded writers、lock timeout、migration crash/restart、encrypted store torn-writeを複数プロセスで検証する。
6. Stage 7/8のtranscript/export round-trip、archive hostile input、restore atomicityを実行する。
7. Stage 9のモデル付きASR RTF、duplicate inference、peak RSS、target Windows PC計測を実行する。
8. Windows検証が通るまではStage 0/1をPARTIAL、Gate A/Eを閉じたままにする。全ゲートが開くまでmain merge / PR作成を行わない。


### 2026-12-06 / CI結果確定・Windows atomic replace診断 / code HEAD `fb9428f`

| 対象 | 結果 | 詳細 |
|---|---|---|
| Linux smoke #682 | **PASS** | [run #682](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47600179899)。400 tests / 105 skipped、27.841s、exit 0。WAV truncated-frame fixture修正後の回帰成功 |
| Stage 4–6 #76 | **PASS (限定範囲)** | [run #76](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47600179888)。fault injection 8/8、queue benchmark build/measure、native core build、VoiceprintDb multiprocess 20/20 |
| Windows #5 | **FAIL** | [run #5](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47600179933)。MSVC x64 Release buildは成功。CTestの `TestAtomicWriteConcurrent` 失敗、Python tests未到達 |
| Windows #6 (diagnostics) | **FAIL** | [run #6](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47600194988)。診断ログで `cannot replace atomic-write-unit-test\\store.bin`、Windows error 5 / `0x00000005` を採取。これはWin32 `ERROR_ACCESS_DENIED`。複数writer実行中のreplace操作が拒否された事実まで確定。OS側sharing/handle状態、replace APIの使い方、temp/destination属性などの根本要因は未確定 |
| Windows #7 | **FAIL** | [run #7](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47600253961)。同じC++ unit testで失敗。Python boundary / audio I/O testsはskip |
| Linux smoke #684 | **PASS** | [run #684](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47600253918)。400 tests / 105 skipped、27.841s、exit 0 |
| Stage 4–6 #78 | **PASS (限定範囲)** | [run #78](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47600253916)。Stage 4/5 fault injection 8/8。Queue benchmark build/measure、native core build、VoiceprintDb multi-process 20/20 |
| Windows DLL / Python boundary | **NOT REACHED** | Windows #5/#6/#7すべてC++ unit testで停止。実 `os.add_dll_directory` handle lifetime、Python input-boundary、audio I/O/eval testsの実行証拠なし |

#### Windows atomic replace failureの確定情報

- 失敗箇所: `TestAtomicWriteConcurrent`、100 concurrent writes中の `WritePrivateFileAtomic`。
- 診断: `cannot replace atomic-write-unit-test\\store.bin (Windows error 5 / 0x00000005)`。
- error 5は `ERROR_ACCESS_DENIED`。単なるテストfixture不備とは扱えず、Windows上のatomic replace実装または競合時のファイル状態に関する実障害として追跡する。
- まだ根本原因は断定しない。replace前後のWin32 API、GetLastError採取位置、destination/tempのopen handle・sharing flags・attributes、並列replace時の挙動を調べる。恒久的な安全性を損なうretryや既存ファイル削除への置換は行わない。
- 診断表示の `\\n` はログ上で改行されず文字列として出ている。次回診断コード整理時に改行escapeを修正する。

#### 今回の判定

Linux側ではWAV truncation fixture修正後のsmokeが再度greenとなり、Stage 4–6の対象範囲も連続してgreen。WindowsはRelease buildまで成功するが、atomic replaceのerror 5によりC++ suiteが止まり、後続のDLL/Python境界検証がブロックされている。よってStage 1およびStage 6全体をPASSへ格上げしない。Stage 4/5はCI対象範囲のみPASS、Stage 6はmultiprocess lost-updateの限定条件のみPASSを維持する。


### 2026-12-06 / Windows atomic replace race diagnosis and bounded retry / HEAD `63fa22f`

#### 原因分析

- #6 の診断で100回×2 writerの並列書き込み中、失敗は `MoveFileExW(..., MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)` の置換段階に限定され、Win32 error 5 (`ERROR_ACCESS_DENIED`) が1件採取された。
- temporary fileはwriterごとにPID + atomic counterで一意化され、書き込み後に `FlushFileBuffers` と `CloseHandle` が完了してからreplaceしている。したがって、今回の再現条件では同一tempの共有や自プロセスのtemp handle未closeが原因ではない。
- destinationを2 threadが同時に置換する競合に対し、Windows側のrename/replaceが一時的な `ERROR_ACCESS_DENIED` を返しても即時失敗としていた。Windows競合結果を吸収するbounded retryがなかったことを直接原因として扱う。
- error 5はACL/readonly等でも発生し得るため、すべてのerror 5を成功扱いにはしない。限定回数・短時間だけ再試行し、継続する場合は元のWin32 errorを保持して失敗させる。

#### 修正

| ファイル | 変更 | 状態 |
|---|---|---|
| `src/file_io.cpp` | replaceに対し最大8回、1/2/4/8/16/32/64msの段階待機を追加。retry対象は `ERROR_ACCESS_DENIED` / `ERROR_SHARING_VIOLATION` / `ERROR_LOCK_VIOLATION` のみ。destinationを削除せず、同じtempを保持してMoveFileExWのatomic replaceを再試行。恒久エラーは最後のGetLastErrorを復元して報告 | IMPLEMENTED、CI待ち |
| `tests/cpp/unit_tests.cpp` | atomic write diagnosticの誤った二重escapeを修正し、エラーごとに正しく改行 | IMPLEMENTED |
| safety | fallbackとしてdestinationを削除してからrenameする処理、非atomic writeへの切替、無制限retryは導入していない | REVIEWED |

修正commit:
- `f864052bd96d81c94263a8dce11782f6f395f609` : Windows transient replace retry
- `63fa22fc72211a2922a32504a68e013c6738fcf0` : diagnostic newline fix、現行HEAD

#### 修正後CI

| Workflow | Run | 状態 | 検証対象 |
|---|---|---|---|
| Windows x64 | [#47613140266](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47613140266) | IN PROGRESS | MSVC build、C++ atomic write race、DLL/Python boundary |
| Linux smoke | [#47613140234](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47613140234) | IN PROGRESS | 全Python/C++ smoke regression |
| Stage 4–6 | [#47613140260](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47613140260) | IN PROGRESS | fault injection、queue、native VoiceprintDb |
| Windows x64 | [#47613164812](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47613164812) | QUEUED | newline-fix後の最終HEADで再実行 |
| Linux smoke | [#47613164799](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47613164799) | QUEUED | newline-fix後の最終HEADで再実行 |
| Stage 4–6 | [#47613164793](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47613164793) | QUEUED | newline-fix後の最終HEADで再実行 |

CIでatomic race testが成功しても、WindowsのDLL/Python境界テストとモデル付き実機性能は別判定とする。修正後runが完了するまでWindows atomic replaceはPASSにしない。


### 2026-12-06 / Windows atomic replace CI確定・追加リファクタ / 検証基準 HEAD `a36a42a`、更新コード HEAD `1e2b71a`

#### 既存修正のCI結果確定（HEAD `a36a42abdb312faf68345583db3a09f75532ac8c`）

| Workflow | Run | 結果 | 実測 |
|---|---:|---|---|
| Windows x64 | [#12](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47613239586) | **PASS** | MSVC x64 Release build、CTest 1/1（1.72s）、Python input-boundary 7/7、Python audio I/O/eval 12/12 |
| Linux smoke | [#689](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47613239691) | **PASS** | CMake ABI shell build、C++ tests、Python suite 400 tests / 105 skipped、offline CER gate |
| Stage 4–6 | [#83](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47613239604) | **PASS (限定範囲)** | Fault Injection、Queue benchmark、native core build、VoiceprintDb two-writer multiprocess 20/20 |

Windows #12のC++ testは従来失敗していた `TestAtomicWriteConcurrent` を含めて成功。Python input-boundary 7 testsには実Windowsの `os.add_dll_directory` handle lifetime test、RIFF declared extent overflow、short WAV header、truncated frame、odd-byte PCM拒否を含む。Python audio I/O/eval 12 testsも実行されOK。従って、Windows DLL/Python検証は「未到達」から「このworkflowの対象範囲でPASS」へ更新する。ただしモデル付きnative load、Sherpa実装のDLL依存解決、実音声モデル推論は別途未検証。

Linux smokeは400 tests / 105 skipped。skipはSherpa/モデル/実データ依存のためであり、PASS対象に含めない。Stage 4–6はCIで実行した範囲のみPASSとし、sanitizer・長時間soak・migration/crash recoveryを含む全網羅とは扱わない。

#### 失敗原因・修正の確定内容

Windows #6/#7で観測した失敗は `WritePrivateFileAtomic()` の `MoveFileExW(MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)` 段階でのWin32 error 5（`ERROR_ACCESS_DENIED`）。一意なtemp fileは書き込み・flush・close後にreplaceしており、同一destinationへの並列replace競合に対し一時的なreplace拒否を即時失敗にしていたことが直接のコード上の原因。error 5のOS内部要因をACL/handle等まで断定したものではない。

- `f864052`: ACCESS_DENIED / SHARING_VIOLATION / LOCK_VIOLATIONに限る最大8回のbounded retryを導入。
- `63fa22f`: 診断ログの改行修正。
- `53d5022`: retry判定を `IsTransientReplaceError()` に分離し、destination pathのwide conversionをretry loop外へ移動。
- `1e2b71a`: 既存destinationがdirectoryでreplaceできない永続エラーを使い、destinationを保持しtemp fileを残さない回帰テスト `TestAtomicWritePreservesDestinationOnReplaceFailure` を追加。

安全性条件: destinationを先に削除しない、非atomic fallbackを設けない、無制限retryをしない。恒久エラーはbounded retry後に元のWin32 errorで失敗させる。

#### 追加リファクタ後のCI状態（HEAD `1e2b71af4fa500028da929343f7af57ba4f2c892`）

| Workflow | Run | 状態 | 詳細 |
|---|---:|---|---|
| Windows x64 | [#14](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47618620421) | **RUNNER未割当で失敗** | job開始・終了時刻が同一秒、runner_id=0、steps=[]。コードテストが実行された証跡なし |
| Linux smoke | [#691](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47618620388) | **RUNNER未割当で失敗** | 同様にrunner_id=0、steps=[]。コンパイル・テスト未実行 |
| Stage 4–6 | [#85](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47618620429) | **RUNNER未割当で失敗** | 同様にrunner_id=0、steps=[]。fault injection未実行 |

これら3 runはworkflow jobがrunnerへ割り当てられず、stepが一つも開始されないままfailureとなった。コード起因のテスト失敗とは判定できない。failed jobsの再実行も同じ状態で終了した。さらに台帳更新commit `bb80f153` 上で起動した smoke #692 / Stage 4–6 #86 / Windows #15 も、jobがrunner_id=0・steps=[]のまま終了または待機し、実テスト未到達であった。従って、`53d5022` / `1e2b71a` の追加リファクタと新規回帰テストは**CI未検証**であり、直前の `a36a42a` のgreen結果を新HEADへ流用しない。Runnerが利用可能になった時点で、Windows・Linux・Stage 4–6の3 workflowをHEAD `1e2b71a` で再実行する。

#### ステージ判定の更新

- Stage 0: PARTIALのまま。Linux/Windows ReleaseのABI shell buildは通過したが、Debug/Release全matrix、Sherpa有効構成、配布物監査の全条件は未完。
- Stage 1: PARTIALのまま。Windows input-boundary 7 testsはPASSしたが、全codec/channel/rate/RIFF variants、実モデルDLL loadは未完。
- Stage 4/5: PASS（CI対象範囲）を維持。sanitizerとsoakは未実施。
- Stage 6: PARTIALのまま。Linux multi-process two-writer 20/20のみ確認。Windows lock/migration/encryption crash条件は未完。
- Stage 7: NOT RUN。
- Stage 8: PARTIAL。archive hostile inputの一部のみ。restore crash recovery/compatibilityは未完。
- Stage 9: PARTIAL。queue単体計測のみ。モデル付きASR RTF、duplicate inference、target Windows実機は未完。
- Gate A～E: すべてCLOSED。main merge / PR作成は行わない。

#### 次の作業順

1. Runner未割当状態が解消した後、HEAD `1e2b71a` のWindows/Linux/Stage 4–6 CIを再実行し、新規永続エラー回帰テストを含めてPASSを確認。
2. Windows atomic writeを複数writer・複数process条件へ拡張し、成功率・retry回数・失敗時のdestination/temp invariantsを記録。
3. Stage 1のRIFF/RF64/W64、JUNK/LIST、odd data size、fmt/data順序、全PCM形式を拡張。
4. Stage 2/3の長時間sample-time drift、rate transition、model-backed lifecycle、複数thread APIを検証。
5. Stage 6のthreaded writers、lock timeout、migration crash/restart、encrypted torn-writeを検証。
6. Stage 7/8 transcript/export round-trip、archive hostile input、restore atomicityを実行。
7. Stage 9のモデル付きASR RTF、duplicate inference、peak RSS、target Windows PC測定を実施。


### 2026-12-06 / Stage 7 transcript normalized/export parity audit / code HEAD f1b986a

#### 現在CIの再確認

| Workflow | Run | 結果 | 証跡 |
|---|---:|---|---|
| smoke | [#699](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47619650484) | **RUNNER未割当** | job runner_id=0、steps=[]、約2秒で終了 |
| Windows input boundary | [#22](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47619650485) | **RUNNER未割当** | job runner_id=0、steps=[]。Windowsテスト未実行 |
| Stage 4–6 | [#93](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47619650486) | **RUNNER未割当** | job runner_id=0、steps=[]。fault injection未実行 |

この挙動は直前の1c53664 / bb80f15 / 1e2b71aから継続している。workflowがfailureという事実は記録するが、runnerが一つも割り当てられずstepが空のため、ソースコードのFAILとは判定しない。HEAD 4eaef5eの変更もCI未検証。直近のPASS証跡は別HEAD a36a42aに限定される。

#### Stage 7で確認した不整合

| 項目 | Python旧実装 | Native C++ | 判定 |
|---|---|---|---|
| normalized event | segment.textを上書き | segment.normalizedへ保存し、元textを保持 | **意味的不一致** |
| JSON export | 元text/normalizedの区別を保持できない | textとnormalizedを別fieldで出力 | **データ欠落** |
| empty normalized body | 空textをイベント段階で破棄 | has_normalized=trueかつ空文字として保持し、SRT/VTT/TXTから非表示 | **出力不一致** |
| SRT cue index | segmentの通し番号 | 表示対象segmentのみ連番 | **cue番号ずれの可能性** |

根拠コード:
- python/sherpa_embed_asr/transcript.py
- src/transcript.cpp (SetNormalized, Shown, Json, Cues, Text)
- include/sherpa_embed_asr/transcript.hpp

#### 実施した修正・テスト追加

- ba56142: Python TranscriptSegmentRecordにnormalizedを追加。元textと分離し、normalized eventは専用fieldへ保存、correction eventはnative同様に元textを更新。
- 7b17bbe: 空文字normalized eventも有効値として受理。
- 876cb52: _shown()で表示テキストを統一し、空normalized segmentをSRT/VTT/TXTから除外。SRT cue番号は実際に出力するcueだけで採番。
- f1b986a: NormalizedTranscriptTestsを追加。空normalized、非空normalized、JSONでの原文保持、SRT/VTT/TXTの表示、correctionとnormalizedの共存を検証する。
- TranscriptSegmentRecord.normalizedは既存のpositional constructorの引数順を壊さないよう末尾fieldに配置。

**重要:** テストは追加したが、CI runner未割当のため実行結果は未取得。現時点では修正の実行PASSを宣言しない。NativeExportParityTestsはモデル・native ASRが存在しない環境ではskipされるため、skipをStage 7 PASS扱いにしない。

#### Stage 7 status

- S7-01 punctuation / normalization / correction: PARTIAL。normalized/correctionイベントの保存意味を修正、回帰テスト追加。実行未確認。
- S7-02 chunk merge / split: NOT RUN。
- S7-03 speaker label / timestamp保持: PARTIAL。既存export testあり。Native/Python全経路の実行再確認待ち。
- S7-04 finalize後transcript不変性: NOT RUN。
- S7-05 JSON/SRT/VTT/TXT encoding・改行・escaping: PARTIAL。既存形式テスト + normalized境界テストを追加、未実行。
- S7-06 dictionary / hotword / homophone: PARTIAL。別suiteに一部テストあり、Stage 7統合として未完。
- S7-07 large transcript memory/time: NOT RUN。

#### 次検証（Stage 7から継続）

1. Runner割当回復後、HEAD 4eaef5eでLinux smokeを実行し、python/tests/test_phase19_transcript.pyを含む全suiteを確認。
2. C++ unit testsにTranscriptNative::SetNormalized / Export / SaveBytes / LoadBytesの同値性テストを追加し、空normalized・文字列escaping・時刻丸め・話者relabelを検証。
3. Python/native synthetic event fixtureをモデル依存なしで共通化し、JSON/SRT/VTT/TXTのbyte-for-byte parityを確認。モデル依存parity suiteのskipに依存しない。
4. correction後にnormalizedが残る場合の表示優先順位を仕様化し、Native/Python双方で一致させる。
5. chunk merge/split、finalize後immutable、large transcriptを実行してStage 7の個別statusを更新。
6. Stage 8 hostile archive / restore atomicityへ進むのは、Stage 7 export/serialization契約の基礎検証後とする。

Gate A–Eは引き続きCLOSED。main merge / PR作成は行わない。


### 2026-12-06 / Stage 7 native transcript export tests added / code HEAD 4eaef5e

#### 追加検証内容

- cc8af3f: model-free C++ unit testにTranscriptNative export assertionsを追加。JSONでraw text + normalized textの保持、empty normalized segmentの保持、SRT/VTT/TXTからの非表示、SRT cue numberingの連番、speaker relabel適用を検証。
- 4eaef5e: C++期待値を実際のnewline/JSON escaping byte列に修正。
- Python側はf1b986aのNormalizedTranscriptTestsで同じケースを検証する構成。Native/Python両方のfixtureは追加済みだが、CI実行は未到達。

#### 最新HEAD 4eaef5e CI

| Workflow | Run | 結果 | job証跡 |
|---|---:|---|---|
| smoke | [#702](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47619847052) | RUNNER未割当 | runner_id=0、steps=0 |
| Windows input boundary | [#25](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47619847062) | RUNNER未割当 | runner_id=0、steps=0 |
| Stage 4–6 | [#96](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47619847092) | RUNNER未割当 | runner_id=0、steps=0 |

従って、C++ compile / CTest、Python syntax / test suiteはいずれも未実行。Stage 7のstatusはPARTIALのまま。

#### 次の検証項目

1. Runner割当回復後、smoke #702相当をHEAD 4eaef5eで再実行し、Python NormalizedTranscriptTestsとC++ TestTranscriptAndBookBytesを実行。
2. TranscriptNative::LoadBytesのhostile numeric values（NaN/Inf、negative/reversed time、invalid flag bits、character/relabel timestamp）を検証し、session restore時に不正状態を受理しないことを確認。
3. Python/native synthetic fixtureのbyte-for-byte export parityをmodel-freeで検証。
4. Stage 7 chunk merge/split、finalize immutability、large transcript testsへ進む。
5. Stage 8 archive corruption / atomic restore testsを拡張する。



### 2026-12-06 / Stage 7 export parity + transcript serialized-data validation / code HEAD d251a0e

#### 追加実装

| Commit | ファイル | 変更 |
|---|---|---|
| db2de4d | src/transcript.cpp | LoadBytesでsegment start/end、character timestamp、speaker relabel timestampのfinite判定。segment/relabelの負時刻と逆転範囲を拒否。unknown flag bitsも拒否 |
| d251a0e | tests/cpp/unit_tests.cpp | transcript bytes内のNaN start / end-before-startを注入し、LoadBytesが拒否して既存Transcriptを保持する回帰テスト |
| cc8af3f | tests/cpp/unit_tests.cpp | normalized export / empty normalized / cue numbering / JSON retentionのNativeテスト |
| 4eaef5e | tests/cpp/unit_tests.cpp | C++ export expected byte stringsのescapeを修正 |

LoadBytesは一時vectorへparseし、最後の検証が完了してからmutex下で既存segments/relabelを置換する。今回の不正時刻テストは、失敗時に既存Transcriptが変更されないことも確認する設計。char/relabel timestampおよびunknown flagsの拒否は実装済みだが、個別のbyte-injection regressionは未追加。

#### HEAD d251a0e CI結果

| Workflow | Run | 結果 | job証跡 |
|---|---:|---|---|
| smoke | [#705](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47619997213) | RUNNER未割当 | runner_id=0、steps=0 |
| Windows input boundary | [#28](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47619997216) | RUNNER未割当 | runner_id=0、steps=0 |
| Stage 4–6 | [#99](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47619997167) | RUNNER未割当 | runner_id=0、steps=0 |

Compile / CTest / Python testsは全て未到達。HEAD d251a0eの実行結果はNOT RUN相当であり、workflow failureをコードFAILへ誤分類しない。

#### 検証状態の更新

- Stage 7: PARTIAL。Python/native normalized semantics修正、Python/C++回帰テストを追加。CI実行待ち。chunk merge/split、finalize immutability、large transcript、model-free byte-for-byte parityは未完。
- Stage 8: PARTIAL。TranscriptNative::LoadBytesの不正数値受理を防ぐ実装とNaN/reversed-rangeテストを追加。実行待ち。Archive entry hostile input、restore atomicity、crash recovery、compatibilityは未完。
- Stage 0/1: PARTIAL維持。Windows/Python境界の最後のgreenはHEAD a36a42aであり、新しいHEADのWindows workflowはrunner未割当。
- Stage 4/5: PASS（CI対象範囲）はHEAD a36a42aに限定。d251a0eで未再実行。
- Stage 6: PARTIAL維持。Linux VoiceprintDb two-writer 20/20はHEAD a36a42aの証拠に限定。

#### 次の実行順

1. Runner割当が回復したらHEAD d251a0eでLinux smoke / Windows / Stage 4–6を実行。C++ TestTranscriptAndBookBytes、Python NormalizedTranscriptTestsを必ず確認。
2. LoadBytesのunknown flags、非finite character/relabel timestampもbyte-injection testに追加。
3. Python/native model-free fixtureのJSON/SRT/VTT/TXT完全一致テストを実装し、model-dependent parity skipを回避。
4. Stage 7 chunk merge/split、finalize後不変性、大量segmentを検証。
5. Stage 8 archive corruption / restore atomicity / crash recoveryへ進む。
6. Gate A–EはCLOSEDを維持。main merge / PR作成なし。



### 2026-12-06 / Stage 8 transcript hostile flags verification added / code HEAD 65e57ec

- tests/cpp/unit_tests.cppでtranscript segment flagsのunknown bit (0x80)をarchive bytesへ直接注入し、TranscriptNative::LoadBytesが拒否し、既存Transcript 2 segmentを保持するテストを追加。
- byte offsetはversion/count/timestamps/UTF-8 stringsから算出したsegment flags field (offset 81)。fixtureの文字列長を変えた場合はoffsetを再計算する必要がある。
- 最新CI: smoke [#707](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47620088853)、Windows [#30](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47620088865)、Stage 4–6 [#101](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47620088796)。全job runner_id=0 / steps=0で未実行。コードFAILではなく環境BLOCKED。
- Stage 8のtranscript loader validationは実装・test追加済みだが、実行結果未取得。char timestamp / relabel timestampのNaN注入テストは次に追加する。



#### 台帳更新後のworkflow再確認（docs HEAD 3e6b79e）

台帳更新commitで起動したsmoke [#708](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47620126221)、Stage 4–6 [#102](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47620126245)、Windows [#31](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47620126218)も、job全件runner_id=0 / steps=0で終了。runner未割当は継続しており、HEAD 65e57ecのコード検証は依然未実行。再実行可能なrunnerが割り当てられるまでCI gateはBLOCKEDとする。



### 2026-12-06 / 台帳再確認・最新CI runner割当状態 / code HEAD 65e57ec

#### 現在ブランチとHEAD

- branch: `refactor/verification-stage4-6`
- 最新 branch HEAD: `4d13139fd059a5039dccf4d0d0a7d9d27eeee005`
- 最新コード変更HEAD: `65e57ecad5c4bbe66dd7b5ba1924a7e4e6946226`
- `4d13139` は台帳更新commitであり、コード変更は `65e57ec` が最新。mainへのmergeおよびPR作成は未実施。

#### 最新HEADで起動したCIの確認

| Workflow | Run | Job | 結果 | 実行証跡 |
|---|---:|---|---|---|
| smoke | [#710](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47620157411) | cmake-abi-shell | **BLOCKED** | runner_id=0、steps=[]、開始から約2秒で終了 |
| Stage 4–6 | [#103](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47620157416) | fault-injection | **BLOCKED** | runner_id=0、steps=[]、開始から約3秒で終了 |
| Windows input boundary | [#32](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47620157421) | windows-x64 | **BLOCKED** | runner_id=0、steps=[]、開始から約2秒で終了 |

上記3 runはいずれもworkflowのconclusion自体はfailureだが、GitHub Actions job payloadでrunner_id=0かつsteps配列が空であることを確認した。checkout、configure、compile、CTest、Python testsのいずれも開始されていない。したがってソースコードのFAILではなく、runner割当不能による環境BLOCKEDと判定する。前回run #708/#102/#31と同じ状態が継続している。

#### 検証結果の確定範囲

- Stage 7 normalized/correction semantics: Python側のraw textとnormalized値の分離、empty normalized保持、表示対象のみのSRT cue採番を実装。Python回帰テストおよびNative C++ export testを追加済み。ただし最新コードHEADでの実行証跡なし。**PARTIAL / 実行待ち**。
- Stage 8 transcript serialized-data validation: LoadBytesにfinite・非負・時刻順序・unknown flag bit検証を追加。NaN segment start、逆転segment range、unknown flag bitの拒否と既存Transcript保持テストを追加済み。char timestamp / speaker relabel timestampの個別byte-injection testは未追加。実行証跡もなし。**PARTIAL / 実行待ち**。
- Stage 0/1/4/5/6/9の既存PASS証跡は、それぞれ過去の対象HEADとworkflow範囲に限定する。今回のHEADに対する再PASSとして流用しない。
- 現在の3 workflowは全てrunner未割当のため、Linux build/test、Windows build/test、Stage 4–6 fault injectionは未実行。CI全体の状態は **BLOCKED**。

#### 次の検証アクション

1. Runner割当が回復したら、最新コードHEAD `65e57ec` 相当でsmoke、Windows input-boundary、Stage 4–6を再実行し、job stepsと実行ログを確認する。
2. TranscriptNative::LoadBytesについてcharacter timestampおよびspeaker relabel timestampのNaN/Inf・負値・逆転範囲をbyte-injection testで追加する。
3. Python/native model-free synthetic fixtureを共通化し、JSON/SRT/VTT/TXTのbyte-for-byte parityを実行する。
4. Stage 7のchunk merge/split、finalize後immutable、large transcriptを追加実行する。
5. Stage 8 archive entry hostile input、restore failure atomicity、crash recovery、旧版互換性を継続検証する。
6. Gate A–EはCLOSEDを維持。main merge / PR作成は行わない。



### 2026-12-06 / Stage 8 transcript timestamp hostile-value tests / code HEAD d14a0f9

#### 追加した検証コード

- commit `d14a0f9` / `tests/cpp/unit_tests.cpp`
- `TranscriptNative::LoadBytes` のtimestamp検証を対象に、保存byte列を破壊した回帰ケースを追加。
- 従来の固定byte offset依存を避けるため、テスト内で `ByteReader` を使って保存フォーマットを走査し、character timestampとspeaker relabel timestampの位置を動的に特定する。
- 追加ケース:
  - character timestamp = NaN → reject
  - character timestamp = +Inf → reject
  - speaker relabel t0 = NaN → reject
  - speaker relabel t1 = negative → reject
  - speaker relabel t1 < t0 → reject
- 既存ケースも保持:
  - segment start = NaN → reject
  - segment end < start → reject
  - unknown segment flag bit → reject
  - trailing byte → reject
- 各失敗ケースで、事前に正常ロードしたTranscriptの `SaveBytes()` が元bytesと一致することを確認し、LoadBytes失敗時の既存状態不変を検証する。
- byte offsetを文字列長やUTF-8 fixture長に固定しない構造へ変更。今後fixtureのsegment/char/relabel数を変更しても、テスト側のschema walkを追従させればよい。

#### HEAD d14a0f9のCI結果

| Workflow | Run | 結果 | Job証跡 |
|---|---:|---|---|
| smoke | [#712](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47644294911) | **BLOCKED** | cmake-abi-shell: runner_id=0、steps=[] |
| Stage 4–6 | [#104](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47644294908) | **BLOCKED** | fault-injection: runner_id=0、steps=[] |
| Windows input boundary | [#33](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47644294901) | **BLOCKED** | windows-x64: runner_id=0、steps=[] |

3 workflowはcommit push直後に起動したが、全jobが約2秒で終了し、runner_id=0・steps=[]。コンパイル、CTest、Python testsは一切開始されていない。workflow conclusionはfailureだが、コード起因のFAILを示すログは存在せず、runner割当不能による環境BLOCKEDと判定する。新規timestamp回帰テストは**追加済み・実行未確認**でありPASSではない。

#### Stage判定

- Stage 7: PARTIAL。normalized/correctionの意味修正とexport regression testsは追加済みだが、CI実行待ち。Python/native byte-for-byte parity、chunk merge/split、finalize immutability、large transcriptは未完。
- Stage 8: PARTIAL。segment/character/relabel timestampとflag validationの実装・回帰ケースを追加。今回もrunner未割当で未実行。Archive entry hostile input、restore atomicity、crash recovery、旧版互換性は未完。
- Stage 0/1/4/5/6/9: 既存の過去HEADに限定した証跡を維持。HEAD d14a0f9の再PASSとは扱わない。
- Gate A–E: CLOSED。main merge / PR作成なし。

#### 次の検証作業

1. Runner回復後、HEAD d14a0f9でsmoke / Windows / Stage 4–6を実行し、C++ `TestTranscriptAndBookBytes` とPython `NormalizedTranscriptTests` の実行ログを確認。
2. Stage 7のPython/native export parityをmodel-freeで共通fixture化し、JSON/SRT/VTT/TXTのbyte-for-byte一致を検証。
3. chunk merge/split、finalize後immutable、大量segmentの回帰テストを追加。
4. Stage 8 archive parserのentry count/name/payload length、trailing bytes、巨大宣言長、duplicate entry、path traversalを検証。
5. Restore失敗時の既存Session不変、atomic replace、crash recoveryを検証。


### 2026-12-06 / Stage 7 model-free Python/native export parity fixture / code HEAD 320462b

#### 実施内容

- `tests/cpp/unit_tests.cpp`: `TestTranscriptAndBookBytes` に正規化・空normalized・話者relabel・character timestamp・backchannelを含むcanonical transcript fixtureを追加し、JSON全体をbyte-exact expected stringと比較。SRT/VTT/TXTも完全一致文字列で比較。
- `python/tests/test_phase19_transcript.py`: `NormalizedTranscriptTests.test_model_free_native_parity_golden_fixture` を追加。C++と同一のfinal/normalized/speaker_relabelイベント相当データを構築し、JSON/SRT/VTT/TXTを同じbyte-exact golden stringsと比較。
- このfixtureはモデル・音声ファイル・native ASR bindingに依存しない。既存の `NativeExportParityTests` はモデル依存でskipされ得るため、そのskipを補完するmodel-free testである。
- JSONの改行escapeをレビュー時に修正し、期待値が実際のLF byteになるようC++/Python両方を揃えた。
- Stage 8 timestamp testsはcommit `d14a0f9` で追加済み。C++ test内のByteReader schema walkによりcharacter/relabel field offsetを動的取得し、NaN/Inf/negative/reversed valuesを注入する。

#### 最新CI（HEAD `320462b`）

| Workflow | Run | 結果 | Job証跡 |
|---|---:|---|---|
| smoke | [#715](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47644465436) | **BLOCKED** | cmake-abi-shell: runner_id=0、steps=[] |
| Stage 4–6 | [#106](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47644465418) | **BLOCKED** | fault-injection: runner_id=0、steps=[] |
| Windows input boundary | [#34](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47644465380) | **BLOCKED** | windows-x64: runner_id=0、steps=[] |

job payloadを確認したところ、3 workflowとも開始・終了が約1～2秒以内、runner_id=0、steps=[]。compile、CTest、Python testsは開始されていない。従って、追加テストの実行結果はNOT RUN、環境状態はBLOCKED。workflow failureをソースFAILと解釈しない。

#### 現在のStage判定

- Stage 7: PARTIAL。Python/native共通のmodel-free golden fixtureを追加し、4 export形式のbyte-exact期待値を定義。未実行のためPASSではない。chunk merge/split、finalize immutability、large transcriptは未完。
- Stage 8: PARTIAL。segment/character/relabel timestampとflagの不正値拒否テストを追加。未実行。archive entry hostile input、restore atomicity、crash recovery、compatibilityは未完。
- Stage 0/1/4/5/6/9: 過去HEADの証跡に限定し、今回HEADでの再PASS扱いにしない。
- Gate A–E: CLOSED。main merge / PR作成なし。

#### 次の検証順

1. Runner回復後、最新HEADでsmoke / Windows / Stage 4–6を再実行し、model-free Python testとC++ unit testが実際に走ることを確認。
2. Stage 7 chunk merge/split境界を調査し、文字・char timestamp・speaker labelの欠落/重複を検証。
3. finalize後immutable契約と大量segment時のメモリ/処理時間を検証。
4. Stage 8 archive entry hostile values、duplicate/path traversal/truncated payload、restore failure atomicityを継続。


### 2026-12-06 / Stage 7 split boundary verification started / code HEAD 06d5ed9

#### 実装・テスト追加

- `tests/cpp/unit_tests.cpp`:
  - `TestSplitPunctuationAndTokenBoundary` を追加。
  - 2 piece境界をまたぐ「 あ、い。う 」の文字分割を検証。
  - 境界時刻ちょうどの文字・tokenは次pieceへ移動することを検証。
  - 句読点は直前の文字と同じpieceに残ることを検証。
  - pieceごとの相対character time / token timeとwall time按分を検証。
- `python/tests/test_chunk_boundary.py`:
  - model-free `SplitSegmentBoundaryTest` を追加。
  - Python `JobStagesMixin._split_segment` に同一fixtureを投入し、piece text / char times / token times / wall shareを検証。
  - この新規テストはmodel・音声ファイル不要。既存の `ChunkBoundaryTest` はZipformerとsynthetic meeting audioに依存するため別扱い。
- 既存の `TestSplitShiftMovesBoundaryChar`、`TestSplitTwoPieces`、`TestSplitEmpty` と合わせ、shift・基本分割・空piece・句読点/token境界をカバーする構成に拡張。

#### 現時点の検証限界

- C++とPythonに同一の期待値を持つmodel-free regression testを追加した段階。CI runnerが割り当てられず、テストは未実行。
- `SplitByPieces` と `_split_segment` の実行時一致は未確認。期待値を同一にしたことは実行PASSを意味しない。
- S7-02は **PARTIAL / test added, not run**。大規模入力、times不足、Unicode whitespace、shift境界の網羅は未完。

#### 最新コードHEAD 06d5ed9 CI

| Workflow | Run | 結果 | Job証跡 |
|---|---:|---|---|
| smoke | [#717](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47644634338) | **BLOCKED** | cmake-abi-shell: runner_id=0、steps=[] |
| Stage 4–6 | [#108](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47644634264) | **BLOCKED** | fault-injection: runner_id=0、steps=[] |
| Windows input boundary | [#36](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47644634406) | **BLOCKED** | windows-x64: runner_id=0、steps=[] |

3 jobとも約2～3秒で終了し、runner_id=0、steps=[]。build / CTest / Python testの開始記録はない。環境BLOCKEDとして記録し、ソースFAILとは判定しない。

#### 次に継続する検証

1. Runner回復後、最新HEADでsmoke / Windows / Stage 4–6を再実行。
2. SplitByPieces / _split_segmentのtimes不足・punctuation-only prefix・Unicode whitespace・shift境界をmodel-free fixtureで追加確認。
3. finalize後immutable契約を調査し、transcript/export後の後続eventによる過去segment改変有無を検証。
4. 大量segmentのJSON/SRT/VTT/TXT生成時間とピークメモリを測定。
5. Stage 8 archive hostile entryとrestore failure atomicityへ進む。


#### 台帳更新commit上のCI再確認

台帳更新commit `a1e47981b1b4e27e4e4aef859ac4b1bffb903255` で起動した以下のworkflowもrunner未割当で終了した。

| Workflow | Run | 結果 | Job証跡 |
|---|---:|---|---|
| smoke | [#718](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47644673312) | **BLOCKED** | runner_id=0、steps=[] |
| Stage 4–6 | [#109](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47644673272) | **BLOCKED** | runner_id=0、steps=[] |
| Windows input boundary | [#37](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47644673318) | **BLOCKED** | runner_id=0、steps=[] |

各jobは約2秒で終了し、runner_id=0・steps=0。台帳変更自体によるCIもテスト実行には到達していない。runner未割当状態が継続しているため、次の判定更新は実際にrunnerが割り当てられたrunのjob steps/logsを取得してから行う。


### 2026-12-06 / Stage 7 split edge-case matrix expanded / code HEAD `f2cb189`

#### 追加したmodel-free検証

- C++ `tests/cpp/unit_tests.cpp` と Python `python/tests/test_chunk_boundary.py` に、同一意味の境界fixtureを追加。
- 追加ケース:
  - character timestampが空配列 / 欠落相当のとき、既存実装のfallbackとして文字が最終pieceへ送られること
  - timestampが文字数より短い場合、存在するtimestampは通常振り分け、残りは最終pieceへ送られること
  - 先頭句読点の後に初めて文字が現れ、その文字が次pieceに属する場合、前pieceはtrim後に空になること
  - U+3000全角空白がpiece境界で文字列に残留せず、両実装で同じtextになること
  - shift適用後に境界と一致する文字は次pieceへ移動し、境界より前の文字は前pieceに残ること
- shift境界fixtureはfloat32でも正確に表現できる `0.875 + 0.125 = 1.0` を使用。浮動小数点丸め誤差で境界条件そのものが曖昧になるfixtureを避けた。
- 追加テストはmodel-freeで、ASR model・音声fixture・native engine bindingに依存しない。

#### 実装レビュー上の観察

- C++ `SplitByPieces` と Python `_split_segment` は、timestamp配列が短い場合に最終pieceの終了時刻をfallbackとして使用する実装で一致している。
- Pythonの `times is None` はpieceごとの再decode経路であり、今回の空配列テストとは別契約。今回のテストは「timestamp配列は存在するが要素数が不足」の経路を対象にする。
- split APIのヘッダコメントは `whole.times` を要求している一方、実装は不足時fallbackを持つ。将来このfallbackを正式契約として維持するか、入力不整合として拒否するかは別途仕様判断が必要。今回のテストは現行挙動を固定する回帰テストであり、推奨仕様を確定したものではない。
- C++/Python双方の実行結果は未取得。テスト追加・コードレビューをPASSと扱わない。

#### CI / 実行状態

- 最新コード変更commit: `f2cb1896886bc38827eee07c2099affd4caa3d08`
- C++テスト追加commit: `f5c70d6eac832369773babb0c5cb386e89268ae2`、境界fixture精度修正commit: `0f60272a8eadfefadd4d49ea5eeb6d6b3cbf204e`
- Pythonテスト追加commit: `f4f599e42d1158c5ab325925c3c1189d89fde9d9`、境界fixture精度修正commit: `f2cb1896886bc38827eee07c2099affd4caa3d08`
- GitHub Actionsのcommit-run照会では、上記commit SHAに紐づくrunは返却されなかった。workflow定義を直接確認した結果、smoke / Windowsはpush triggerあり、Stage 4–6は対象branchへのpushとworkflow_dispatchを定義している。trigger設定自体は存在するが、run未返却の原因は未確定。現時点ではrun URL / job steps / test logを確認できず、C++ build・CTest・Python testsは **NOT RUN / 未確認** とする。以前のrunner_id=0のBLOCKED証跡を今回commitのrunとして流用しない。
- Stage 7 S7-02: **PARTIAL**。model-free split edge tests追加済み、実行未確認。merge behavior、欠落timestamp仕様、Unicode whitespace全範囲、large transcriptは未完。

#### 次の検証順

1. Actions runがcommitに紐づいていない原因を確認する。workflow定義上のpush/branch filterは存在するため、repository Actions設定・GitHub側run登録・連携APIの取得範囲を切り分ける。手動dispatch可能なら最新HEADでsmoke / Windows / Stage 4–6を起動。
2. runnerが割り当てられたら、C++ `unit_tests` とPython `SplitSegmentBoundaryTest` の3新規テストを含む実行ログを取得。失敗はC++/Python別に分類し、差分があれば実装を修正。
3. finalize後immutabilityについて、event順序・normalized/correction/relabel・export snapshotの契約をコードから確定し、Python/native双方の回帰テストを追加。
4. 大量segmentのJSON/SRT/VTT/TXT生成時間・peak RSSを測定。
5. Stage 8 archive entry hostile values、restore failure atomicity、crash recoveryへ進む。
6. Gate A–EはCLOSEDを維持。main merge / PR作成なし。


### 2026-12-06 / Stage 7 transcript late-event isolation review / code HEAD `35179e6`

#### finalize後の変更契約レビュー

- `TranscriptStore` / `TranscriptNative` に「finalized後は一切変更不可」とするfreeze flagやfinalize APIは存在しない。
- これは現行仕様上、直ちに不具合とは判定しない。確定segmentの後に正文化（normalized）、適用済み訂正（correction）、利用者編集、話者relabelが届き、表示・exportへ反映される設計である。docs/REALTIME_FEEDBACK.md も、確定文の編集と話者の後続relabelを明示している。
- したがって今回の検証契約は「final eventで確定したsegmentの時刻・live speaker・char timestampsは、別segmentへの後続eventや新規finalの追加で勝手に変わらない。一方、対象segmentに明示的に対応するnormalized/correction/edit/relabelだけが許可されたfieldを変更する」と整理した。
- C++ `TranscriptNative` と Python `TranscriptStore` の双方にmodel-free regression testを追加:
  - segment Aのnormalized/correctionはAだけを変更し、Bのraw text / timing / speaker / charsを維持
  - 未適用correctionは無視
  - 一致しないtimestampへのnormalized/editは既存segmentを変更しない
  - segment Bのuser editはBのtextとnormalizedを更新し、Aには波及しない
  - 後続segment Cの追加はA/Bを変更しない
  - speaker relabelは表示speakerを更新するが、元のspeaker_liveを保持
- このテストは「finalized recordの完全immutable」を要求しない。許可された後続eventによる変更と、無関係なeventによる不変性を分離して検証する。

#### 最新コードHEADのCI

| Workflow | Run | Job | 結果 | 実行証跡 |
|---|---:|---|---|---|
| verification-stage4-6 | [#126](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47647148377) | fault-injection | **BLOCKED** | job steps=[]、job log取得はBlobNotFound |
| Windows input boundary | [#55](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47647148366) | windows-x64 | **BLOCKED** | job steps=[]、job log取得はBlobNotFound |
| smoke | [#732](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47647148381) | cmake-abi-shell | **BLOCKED** | job steps=[]、job log取得はBlobNotFound |

- workflow runはGitHub APIから取得できたが、全jobのsteps配列は空。job log endpointもBlobNotFoundを返し、checkout/build/CTest/Python testsが開始された証跡は得られなかった。
- job payloadからrunner_idは今回取得できていないため、過去runのrunner_id=0を今回へ転用しない。workflow conclusionはfailureだが、コード起因のFAILを示すstep/logは存在しない。現時点の判定は環境・証跡取得 **BLOCKED**、テスト実行結果は **NOT RUN / 未確認**。
- 最新コードHEAD `35179e6` での新規split testとlate-event isolation testは追加済みだが、C++ build / CTest / Python testsは未実行。

#### Stage 7判定と次の作業

- S7-02: PARTIAL。句読点/token境界、timestamp不足、punctuation-only prefix、U+3000 whitespace、shift exact boundaryのmodel-free test追加済み。実行待ち。
- S7-04: PARTIAL。許可された後続eventと無関係eventの分離テストを追加。freeze/finalize APIは存在せず、現仕様に即したisolation契約を検証対象とした。実行待ち。
- S7-07: NOT RUN。大量segmentのJSON/SRT/VTT/TXT生成時間とpeak RSSは未測定。
- 次は、CI jobが実際にstep開始する状態の復旧・再実行を優先し、その後にlarge transcript measurementへ進む。Archive hostile input / restore atomicityも未完。
- Gate A–EはCLOSED。main merge / PR作成なし。


#### 台帳更新commit `b25f78b` で起動したCIの再確認

| Workflow | Run | Job | 結果 | 実行証跡 |
|---|---:|---|---|---|
| verification-stage4-6 | [#127](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47647210517) | fault-injection | **BLOCKED** | job steps=[] |
| smoke | [#733](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47647210295) | cmake-abi-shell | **BLOCKED** | job steps=[] |
| Windows input boundary | [#56](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47647210266) | windows-x64 | **BLOCKED** | job steps=[] |

- 台帳commitに対する3 workflowはrun recordとjob recordまでは取得できたが、job stepsは全件空。job logs endpointはBlobNotFoundで取得できず、checkout / build / CTest / Python testsの実行を確認できない。
- workflow conclusionはfailure。runner_idは今回のjob resultから取得できていないため、runner_id=0とは断定しない。コードFAILの根拠もないため、環境・実行証跡取得BLOCKED / test NOT RUNを維持。
- 最新コードHEAD `35179e6` と台帳更新HEAD `b25f78b` の区別を維持し、台帳更新によるworkflow結果をコードテストPASSとして扱わない。


### 2026-12-06 / Stage 8 archive decoder hostile-entry matrix / code HEAD `5d2d8f2`

#### コードレビューで確認した既存実装

対象: `src/archive.cpp` の `EncodeArchive` / `DecodeArchive`.

- Entry名は1〜64 bytes、制御文字・DEL・'/'・'\\'を拒否。
- duplicate entryを拒否。
- entry countは最小entry sizeからreserve前に上限検証。
- payload lengthはByteReaderの残量検証で切り詰めを拒否。
- 全entry parse後にtrailing bytesを拒否。
- decode結果は一時vectorに構築し、全検証成功後に `*entries = std::move(out)` でcommitするため、失敗時に呼出側vectorを維持する構造。

#### 追加したC++ model-free test

- commit: `5d2d8f2dfc1a350c6e534ec2882c9c5ac9741583`
- file: `tests/cpp/unit_tests.cpp`
- `TestArchiveDecodeHostileNamesAndAtomicity` を追加し、DecodeArchiveを直接テスト。
- 不正Entry名:
  - `../escape` path traversal
  - `nested/file` slash
  - `nested\\file` backslash
  - control byte
  - empty name
  - 65-byte name
- 構造不正:
  - duplicate entry
  - count = UINT32_MAX
  - truncated entry name
  - 宣言payload長より短いpayload
  - trailing byte
- 各rejectケースで、事前に設定したsentinel entryが完全に維持されることを検証。
- 正常1 entryでsentinelが置き換わること、正常0 entryで出力vectorがemptyになることも検証。
- 既存 `TestSettingsPackIo` のduplicate encode、trailing bytes、巨大entry count、UINT64_MAX payload lengthケースを補完する。既存sealed archive testsは暗号化・wrong key・tamperを別軸で検証している。
- 実装変更は行っていない。現行decoderの拒否・atomic output behaviorをテストで固定した段階。

#### 最新コードHEADのCI確認

| Workflow | Run | Job | 結果 | 証跡 |
|---|---:|---|---|---|
| Windows input boundary | [#60](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47649505099) | windows-x64 | **BLOCKED** | steps=[] |
| smoke | [#737](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47649505120) | cmake-abi-shell | **BLOCKED** | steps=[] |

- commit-run照会で上記2 runを取得。各job stepsは空配列。checkout/build/CTest開始の証跡なし。Stage 4–6 workflow runは今回commit SHAに対して返却されなかった。
- workflow conclusionはfailureだが、job steps/logが存在しないためコード起因FAILとは判定しない。実行環境・証跡取得BLOCKED、C++ build/CTestはNOT RUN。
- 以前のrunner_id=0は今回のrun payloadでは確認できないため転用しない。

#### Stage 8判定

- S8 archive parser: PARTIAL。entry name/count/duplicate/truncated payload/trailing bytes/path traversal/backslash/control byteのhostile matrixを追加。テスト実行待ち。
- S8 restore atomicity: NOT RUN。Session restore側でparse failure時の既存Session状態不変をまだ検証していない。
- S8 crash recovery: NOT RUN。atomic file replacement中断・temporary file残留・旧ファイル保持をfault injectionで確認していない。
- S8 compatibility: NOT RUN。version 1 fixtureのround-tripおよび将来version拒否・旧fixture互換を独立確認していない。

#### 次の検証

1. `ReadArchive` とSession restore callerを追跡し、DecodeArchive failureから既存Session stateへのcommit pathがatomicかを確認。既存状態保持をC++ model-free testで追加。
2. `WritePrivateFileAtomic` のtemporary file / rename / fsync semanticsをOS別に調べ、失敗注入可能な境界を特定。crash recovery testを設計。
3. Archive v1 golden byte fixtureを作成し、Encode/Decode round-tripとunknown version rejectionを追加。
4. Stage 7 large transcript generation time / peak RSS測定のベンチを追加。
5. CI jobがstepを開始するまで、テストはNOT RUN / BLOCKEDとして扱う。Gate A–E CLOSED、main merge / PR作成なし。


### 2026-12-06 / Stage 8 SessionAudio restore range overflow / code HEAD `1046226`

#### Restore path inspection

- `Engine::ImportSession` reads and decodes the archive before touching engine state.
- It validates transcript and audio into temporary `TranscriptNative probe` / `SessionAudio probe` objects before the apply section.
- `SessionAudio::LoadBytes` also parses into a local `spans` vector and swaps it under lock only after `ByteReader::done()`, so ordinary parse failure preserves the existing audio.
- Review found one malformed-input gap: `prev_end = s.start + pcm.size()` could signed-overflow for a hostile span starting at INT64_MAX. Negative starts were indirectly rejected by ordering against initial prev_end=0, but neither condition was explicit.
- This was a concrete parser correctness issue, not merely missing test coverage.

#### Fix and tests

- source commit `0267dcc6e8572a04a01a0ae29bd7bf7a601c2152`: `src/session_audio.cpp`
  - explicitly reject negative span start
  - reject sample count greater than `INT64_MAX - start` before addition
  - only compute/update prev_end after the safe range check
  - add `<limits>` for the signed bound
- test commit `10462266a96a30a844f1b5e5c2499ebcd4a6e5a0`: `tests/cpp/unit_tests.cpp`
  - after successful load, truncated bytes must fail and preserve existing `SaveBytes()`
  - a span at INT64_MAX with one sample must fail and preserve existing state
  - a negative span start must fail and preserve existing state
- No ASR model/audio engine required. These are model-free SessionAudio tests.
- Tests have not executed; no PASS claim.

#### Session import atomicity boundary still under review

- Archive decode, transcript parse, and audio parse happen before `Drain()` / engine mutation.
- The transcript/audio LoadBytes implementations parse to temporaries before commit. Diarizer `LoadState` is documented in caller comment as leaving state unchanged on failure.
- However, `ImportSession` mutates transcript/audio/diarizer and clears related session state before its final `ApplySettings(..., true)` call. The earlier `ApplySettings(..., false)` is a validation pass, but the apply pass still invokes operations that can fail (voiceprint persistence, dictionary/hotword/homophone/speaker/options application). The code currently has no single rollback transaction spanning all these components.
- This is a candidate partial-restore risk. Do not label it confirmed data loss until failure paths are reproducibly injected. Next task: identify a deterministic late-apply failure (e.g. filesystem failure after successful preflight) and assert either rollback or explicitly document component-wise commit semantics. Prefer staged state + single commit if a safe transaction can be implemented.
- `WritePrivateFileAtomic` review: POSIX writes unique O_EXCL temp, fsyncs file, closes, renames, and unlinks temp on failure; Windows writes unique CREATE_NEW temp, FlushFileBuffers, then MoveFileEx(REPLACE_EXISTING|WRITE_THROUGH) with bounded retry and cleanup. Directory fsync is not present on POSIX; power-loss durability of rename metadata is therefore not fully guaranteed. Windows directory durability semantics differ. Crash recovery / temp orphan tests remain open.

#### Latest CI at code HEAD `1046226`

| Workflow | Run | Job | Result | Evidence |
|---|---:|---|---|---|
| smoke | [#740](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47649662185) | cmake-abi-shell | **BLOCKED** | steps=[] |
| Stage 4–6 | [#134](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47649662148) | fault-injection | **BLOCKED** | steps=[] |
| Windows input boundary | [#63](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47649662191) | windows-x64 | **BLOCKED** | steps=[] |

- All three run/job records were returned; all job step arrays are empty and workflow conclusions are failure. No checkout, compile, CTest, or Python test execution evidence exists.
- Current runner_id was not available in the job summaries. Do not attribute the run to runner_id=0. Classification: CI environment/evidence **BLOCKED**, tests **NOT RUN**; not a source-code FAIL.
- Stage 8 archive parser tests and SessionAudio range regression tests are added but unexecuted.

#### Updated Stage 8 status and next verification

- S8-01 archive decoder hostile values: PARTIAL, tests added, not run.
- S8-02 SessionAudio parse failure atomicity: PARTIAL, ordinary truncated + negative + overflowing range tests added, not run.
- S8-03 full Engine::ImportSession transaction: OPEN / risk identified, late settings-apply rollback not proven.
- S8-04 atomic file replacement / crash recovery: OPEN, file flush/rename paths reviewed, no fault injection and no power-loss test.
- S8-05 compatibility: OPEN, no independent v1 golden byte fixture / unknown-version matrix yet.
- Next:
  1. Design deterministic fault injection for late `ApplySettings(..., true)` failure and test ImportSession state rollback/commit semantics.
  2. Add Archive v1 golden byte fixture and unknown-version rejection test.
  3. Add fault-injectable WritePrivateFileAtomic tests for write/fsync/rename failures and verify old destination + temp cleanup.
  4. Return to Stage 7 large transcript generation-time / peak RSS benchmark.
  5. Re-run CI when job steps begin executing. Gate A–E CLOSED; no main merge / PR.


### 2026-12-06 / Stage 8 archive compatibility + atomic replace failure tests / code HEAD `4a62dfc`

#### 追加した検証

- `TestArchiveDecodeHostileNamesAndAtomicity` にArchive v1 canonical byte fixtureを追加:
  - `SEASET01 | version=1 | count=1 | name="a" | payload_len=1 | payload="b"`
  - `EncodeArchive` の出力がfixtureとbyte-for-byte一致すること
  - fixtureを `DecodeArchive` するとentry name/dataが一致すること
  - version=2を拒否し、呼出側sentinel entriesを維持すること
- `TestAtomicFileReplaceFailurePreservesDestination` を追加:
  - destination pathに既存directory + sentinel fileを作成
  - `WritePrivateFileAtomic` のreplaceを失敗させる
  - 既存directoryとsentinel内容が維持されること
  - destinationと同じprefixのtemporary fileが残らないこと
- Stage 8はこれでdecoder hostile inputs / v1 byte compatibility / unknown version / output atomicity / replace failure cleanupのmodel-free testを持つ。全て未実行。

#### CI確認

- 最新コードHEAD `4a62dfc` の `fetch_commit_workflow_runs(event=push)` はrunを返さず、combined statusも空。従って最新HEADに対するCI実行証跡は現在取得できていない。
- 直前コードHEAD `1046226` のsmoke #740 / Stage 4–6 #134 / Windows #63は全job steps=[]でBLOCKED。これらを最新HEAD `4a62dfc` のrun結果として扱わない。
- 最新HEADのC++ build / CTestは **NOT RUN / 未確認**。

#### Atomicity / durabilityの未完項目

- `WritePrivateFileAtomic` のrename failure時に既存destinationを維持し、temp cleanupするテストを追加した。
- write途中失敗 / fsync失敗 / close失敗の注入はまだできていない。
- POSIX directory fsyncが無いため、電源断時のrename metadata durabilityは未保証。Windowsのwrite-through replacementとは別に評価する。
- `Engine::ImportSession` のlate settings apply失敗時に全componentをrollbackできるかは未解決。候補リスクとして保持し、再現なしに確定不具合とは扱わない。

#### 次の検証開始

1. Session importのlate apply failureを再現可能にするため、test seam / dependency injectionを最小範囲で設計する。実装にfailpointを常設する場合はproduction APIに露出させず、test-only buildに限定する。
2. 先に `ApplySettings(..., true)` の各操作の失敗条件を棚卸しし、preflight pass後に失敗可能な操作を分類する。
3. `WritePrivateFileAtomic` にtest-only fault seamを設け、write/fsync/close/renameの各失敗で既存destinationとtemp cleanupを検証。
4. その後Stage 7 large transcript benchmarkへ戻る。
5. Gate A–E CLOSED、main merge / PR作成なし。


### 2026-12-06 / Stage 8 import transaction risk narrowed to voiceprint persistence / source review

#### Follow-up inspection

- `src/voiceprint.cpp`:
  - `ProbeVoiceprintBytes` only calls `oed::Store::LoadBytes` on a temporary store.
  - `ImportVoiceprintBytes` additionally rejects a locked configured store when a backing store path exists; after replacing the in-memory store and reseeding, it calls `impl_->db.Save`. If save fails it restores the prior voiceprint DB and seeded state.
- `src/session_archive.cpp`:
  - transcript and audio probes are performed before apply.
  - then `Drain()`, `WorkLock()`, diarizer state load, transcript load, audio load/clear, channel/merger/LLM state clear, and session time-axis update happen.
  - only after these mutations does `ApplySettings(..., true)` import voiceprints.
- Therefore a valid archive containing `voiceprints.oed` can pass the current preflight parse but fail during actual import because the destination voiceprint store is locked or cannot be persisted. The voiceprint component rolls back internally, but transcript/audio/diarizer/session axis changes already made by ImportSession are not rolled back.
- This is a source-level transaction gap. No runtime reproduction has been performed, and no claim is made that a user dataset has been lost. Test and fix remain required.
- Follow-up review eliminated several weaker candidates: `ReplaceHomophoneEvidence` has no negative return path for malformed lines; `ApplySpeakersJson` returns success while reporting rename warnings; `SetHotwords` on a ready Sherpa engine returns accepted count; dictionary syntax is checked in preflight and reparsed on apply.
- S8-03 remains OPEN / confirmed code-path gap, runtime reproduction pending.

#### Latest code/test verification status

- Latest code HEAD remains `4a62dfcb3f069545711af6be1f3cf8cc376ce2d6`; archive v1 golden, version rejection, atomic replacement failure, hostile entry and SessionAudio range tests are not run.
- CI run lookup for this exact HEAD returned no workflow runs and combined commit status is empty. Do not infer PASS or BLOCKED from the previous HEAD's run.
- Latest plan commit before this entry: `c69143733541118209adc1e2e3dae814b377fbb9`.


### 2026-12-06 / Stage 8 test wiring audit and latest CI evidence / code HEAD `8eec02e`

#### Test wiring audit finding and correction

- Audited all C++ unit test definitions against `main()` in `tests/cpp/unit_tests.cpp`.
- The new `TestArchiveDecodeHostileNamesAndAtomicity` function had been added but was not invoked by `main()`. This was caught in the wiring audit before treating the test as active.
- Existing `TestAtomicWritePreservesDestinationOnReplaceFailure` already covers destination preservation and temporary cleanup, and is invoked by `main()`. A redundant second test was removed rather than keeping duplicate coverage.
- commit `8eec02e37ce9e7bced0dee8b52c2f0fc7d64af4a` adds the missing `TestArchiveDecodeHostileNamesAndAtomicity()` call.
- Static source audit now finds 44 `static void Test...` definitions and **0 uncalled test functions** in `main()`. This is source-level wiring evidence only; it does not prove compilation or runtime success.
- New archive test includes hostile names/count/payload/trailing cases, sentinel preservation, Archive v1 byte-exact golden roundtrip and unknown-version rejection.
- Existing atomic replace failure test remains the single test for that behavior.

#### Latest code HEAD CI evidence

| Workflow | Run | Job | Result | Steps |
|---|---:|---|---|---|
| Stage 4–6 | [#140](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47650022376) | fault-injection | **BLOCKED** | [] |
| Windows input boundary | [#69](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47650022339) | windows-x64 | **BLOCKED** | [] |
| smoke | [#746](https://github.com/cocomohacomo/sherpa-embed-asr/actions/runs/47650022272) | cmake-abi-shell | **BLOCKED** | [] |

- All three run records and job records were retrieved. All job step arrays are empty; no checkout, compiler, CTest, or Python step began. Run conclusions are failure, but no execution step/log exists to attribute failure to source.
- Combined commit status returned an empty status list.
- Classification for HEAD `8eec02e`: CI **BLOCKED**, C++/Python tests **NOT RUN**. Do not call these code failures or passes.

#### Next verification started: Session restore transaction

- Continue S8-03 with the strongest source-level failure path identified above: valid voiceprint bytes pass `ProbeVoiceprintBytes`, but `ImportVoiceprintBytes` can reject a locked backing store or fail persistence.
- Verify whether an internal Engine test can instantiate diarization and a locked `VoiceprintDb` without model files; if not, extract a small internal restore-commit coordinator and test its staged commit/rollback behavior.
- Do not add production-visible failpoint APIs. Test-only seams must be compile-time guarded or injected through internal interfaces.
- Keep the existing SessionAudio range overflow fix and tests as PARTIAL / not run until CI or a local build produces execution evidence.
- Gate A–E remain CLOSED. No main merge / PR.

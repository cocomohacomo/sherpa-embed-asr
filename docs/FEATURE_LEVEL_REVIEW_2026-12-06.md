# 機能別・全体コードレビュー (2026-12-06)

対象: `cocomohacomo/sherpa-embed-asr`  
レビュー基準 HEAD: `98cebc7f9695550aad4309036114583f61fa8220`  
対象範囲: C++ core / C ABI / Python API / audio I/O / streaming / diarization / text pipeline / storage / evaluation / build & CI  
方式: 現行ソース静的追跡、既存レビューとの重複照合、直近 GitHub Actions のログ確認  
変更制約: **本体コード、既存テスト、ビルド設定、workflow、モデル、配布物は変更しない。レビュー文書のみ追加。**

## 1. 読み方と判定基準

- **確認済み**: 現行ソースの制御フロー・データ処理から欠陥または無駄が直接読み取れる。実環境での影響範囲は別途確認する場合がある。
- **CI確認**: GitHub Actionsの実ログで失敗を確認した。
- **要再現**: 競合、OS依存、モデル依存、異常入力など、静的所見だけでは発生条件・影響を確定できない。
- **設計改善**: 不具合とは断定せず、責務分離・計算量・メモリ・観測性を改善する提案。
- 優先度: P1 = データ欠落・ビルド不能・APIの重大な破綻、P2 = 状態整合性・性能・セキュリティ・堅牢性、P3 = 保守性・軽微な重複。

本書は既存の `CODE_REVIEW_2026-12-06.md`、`DEEP_CODE_REVIEW_2026-12-06.md`、`STAGED_DEEP_CODE_REVIEW_2026-12-06.md` を統合し、機能境界を横断して重複・依存関係を整理したインデックスである。既存報告の詳細な根拠・テスト案は各文書も参照すること。

## 2. 全体評価

機能数に対して、Engineを中心にVAD、PCM保持、複数チャンネル、複数回decode、speaker split、language route、diarization、text correction、session recording、event deliveryが密結合している。局所的な速度改善よりも、次の4点を先に整えるべきである。

1. **入力と時間軸の契約を固定**: PCM byte framing、sample rate、resampler flush/delay、segment identityを明示する。
2. **stream/job lifecycleを一元化**: feed/finish/close/abort、queue submit/stop、worker failureを状態機械として定義する。
3. **メモリ上限を実データ量で制御**: job件数ではなくpending PCM bytes/samples、decoder peak memory、session archiveサイズで制限する。
4. **Engineの機能境界を分離**: stream state、decode context、speaker state、text pipeline、persistenceを独立した所有権・インターフェースへ分ける。

### 機能別リスク概観

| 機能 | 主な懸念 | 優先度 |
|---|---|---|
| Build / distribution | sherpaなしビルド失敗、build optionと実装の不一致 | P1 |
| Audio input / decode | PCM byte欠落、破損WAVの黙示repair、Windows sample skip | P1 |
| Resampling | flush/遅延契約、chunk単位の一時配列 | P1相当〜P2 |
| Python API lifecycle | 例外後のactive stream残留、close後状態、timestamp key衝突 | P2 |
| VAD / segmentation / PCM | ring front erase、コピー、multi-channelバッファ増殖 | P2 |
| ASR decode | finalごとの複数推論、language serial scan、rescueの予算不明 | P2 |
| Parallel finalization | byte budget不足、stop/submit競合、worker自己detach | P1相当〜P2 |
| Diarization / voiceprint | speaker count不一致、AHC高コスト、store migration race | P1〜P2 |
| Text / correction | stage順序・責務の分散、eventとexportの意味差 | P2 |
| Transcript / session | archive peak memory、JSON組立、restore validation | P2 |
| C ABI / ctypes | channel plane多重確保、固定長stats buffer、callback destroy | P2 |
| Evaluation / CI | no-sherpa compile gate、fault injection・performance gate不足 | P1〜P2 |

## 3. 機能別レビュー

### A. Build system・配布・ABI shell

**A-01 [P1 / CI確認] sherpa-onnxなし構成でcoreがコンパイルできない**
- 対象: `src/engine_impl.hpp`, `src/engine_decode.cpp`
- Smoke #579 の `cmake-abi-shell` ログで `Engine::Impl::LangModel` に `rec` が存在しないコンパイルエラーを4箇所確認（engine_decode.cpp:64, 67, 277, 282）。
- 直近 #580 はrunner shutdown / exit 143で途中終了し、テスト到達を確認できない。#579はコンパイルエラーで失敗している。
- 推奨: sherpa依存フィールド・呼び出し箇所のfeature guardを統一する。sherpa有/無の両構成で全production translation unitをビルドする。

**A-02 [P2 / 確認済み] 宣言されたFetchSherpa optionが実際の依存取得を制御していない**
- 対象: `CMakeLists.txt`
- `SHERPA_EMBED_ASR_FETCH_SHERPA` が公開optionとして存在する一方、確認したbuild pathでは実際のFetchContent取得対象になっていない。
- 推奨: pinned fetchを実装するかoptionを廃止・deprecated化し、外部依存の契約を明記する。

**A-03 [P2 / 設計] engine_impl.hppが依存ハブ化**
- 対象: `src/engine_impl.hpp`
- audio conditioning、channel、diarization、text、voiceprint、session audio、model/configが同じ内部ヘッダーへ集まり、多数のtranslation unitからincludeされる。
- 推奨: `StreamState`、`ChannelState`、`DecodeContext`、speaker/text/storage interfaceを分離し、実装詳細とheavy includeを局所化する。

**A-04 [P2 / テスト設計] C++ unit testの手動source listがproduction targetと乖離し得る**
- 推奨: 内部unit testは維持しつつ、全production objectをfeature matrixごとにcompile-only検証するtargetを設ける。

**A-05 [P3] FetchContent APIのdeprecated usage**
- nightly CMake 4.5系で警告が出ている。依存構成を確認してMakeAvailableへ移行する。

### B. Audio input・PCM形式・decoder

**B-01 [P1 / 確認済み] raw int16 bytesのchunk境界でデータが欠落**
- 対象: `python/sherpa_embed_asr/api.py:to_float32, Transcriber.feed`
- chunk単位でint16化するため、奇数byte末尾を捨て、次chunkの先頭byteと再結合しない。
- 推奨: byte-stream専用carryをstream stateに持たせる。finish時に奇数byteが残れば明示エラーにする。全byte partitionで一括入力とbit-identical parityをテストする。

**B-02 [P1 / 確認済み] WAV fallbackが不完全frameを正常データとして返す**
- 対象: `python/sherpa_embed_asr/audio_io.py:read_wav`
- frame alignmentに合わせて末尾byteを無通知で切り捨てる。今回追加したR-01 characterization testの対象。
- 推奨: strict decodeを既定にし、互換repairを選ぶ場合は切り捨て量を診断情報に出す。

**B-03 [P1 / 確認済み] Windows Media Foundation decoderがsample取得失敗をスキップ**
- 対象: `src/audio_decode.cpp:DecodeWithMediaFoundation`
- sample buffer取得/lockの失敗経路で、そのsampleを欠落させて継続する箇所がある。
- 推奨: 必須sampleの失敗はdecode failureとして返し、部分データ成功を許す場合は欠落sample数・時間範囲を明示する。Windows実機fixtureを追加する。

**B-04 [P2 / 確認済み] sample_rate=0が既定16kHzに化ける**
- 対象: `api.py:load_audio, Transcriber.feed`
- `sample_rate or SAMPLE_RATE` が0を未指定と同一扱いにする。Noneのみをdefault扱いし、0/負数は副作用前に拒否する。

**B-05 [P2 / 確認済み] native decoderロード障害を「decoderなし」に丸める**
- 対象: `audio_io.py:_decoder`
- 広い例外捕捉により、未検出と依存DLL/ABIロード失敗が同じfallback経路へ入る。
- 推奨: NOT_FOUND / LOAD_FAILED / ABI_MISMATCHを区別し、ロード後の失敗を隠さない。

**B-06 [P2 / 設計] decoderの入力・出力メモリが重複**
- 対象: `audio_io.py:decode_audio`, `src/audio_decode.cpp`
- bytes入力の複製、compressed bufferとdecoded PCMの同時保持、全ファイルdecode後の変換がピークRSSを押し上げる。
- 推奨: path-based streaming decodeまたはbounded block decodeを優先。memory APIは最大入力サイズを定義し、C ABIのbuffer lifetimeを守れる範囲でcopyを減らす。

**B-07 [P2 / 要再現] decoder戻りmetadata・float PCMの境界検証**
- frames/channels/sample_rate/null pointer/積のoverflow、NaN/Inf、範囲外floatをnative/Pythonの入口で同じ契約にする。fault injectionが必要。

**B-08 [P2 / 設計] multi-channelの単純平均を万能fallbackにしない**
- 逆相・片側ノイズ・片側発話で相殺やSNR低下が起こり得る。channel mode選択とconditioningの結果をstatsへ記録する。

### C. Resampling・stream time

**C-01 [P1相当 / 要再現] streaming Resamplerに明示flushがなく、終端出力契約が曖昧**
- 対象: `audio_io.py:Resampler`
- chunk間stateは持つが、終端のfilter tail、出力frame数、group delay補償が明示されない。
- 推奨: process/flush API、padding policy、出力長、delay compensationを仕様化する。複数rateと全partition parityを比較する。

**C-02 [P2 / 確認済み] chunk毎の一時配列・畳み込みコスト**
- `concatenate`、`convolve`、`arange`、`interp`をchunk毎に作る。小chunkほど配列確保とPython呼び出しの割合が増える。
- 推奨: rational phase accumulatorを持つstateful polyphase kernel/native pathを候補とし、CPU/RSS/latency/出力品質を同時比較する。

**C-03 [P2 / 確認済み] resample APIごとに品質とfallbackが異なる**
- scipy polyphase、linear fallback、streaming anti-alias filterが併存し、環境により同じ名称の処理品質が変わる。
- 推奨: quality modeを明示し、実際に選ばれた実装をstatsに記録する。

**C-04 [P2 / 観測] FIR group delayをAPI時刻軸へどう反映するか未確定**
- Stage 2 R-05は48kHz→16kHzのimpulse peakが9 output samples遅れる現在挙動を記録する。これは直ちに誤りとは限らないが、音声timestamp・VAD境界・chunk playbackの契約と整合させる必要がある。

### D. Python API・Native wrapper・stream lifecycle

**D-01 [P2 / 確認済み] feedがvalidation前にstreamを開始する**
- 対象: `api.py:Transcriber.feed`
- rate変更などの例外でactive stateだけが残る経路がある。入力を副作用前にvalidateする。

**D-02 [P2 / 確認済み] transcribe例外後のnative stream resetが保証されない**
- 対象: `api.py:Transcriber.transcribe`
- finallyはpartial/queueing設定を戻すが、途中例外時のabort/resetを保証しない。明示的 lifecycle stateとabort pathが必要。

**D-03 [P2 / 確認済み] finishがtransactionalでない**
- flush / wait_text / drain / export / resetの途中で失敗すると、native streamとwrapper stateの整合が崩れ得る。
- 推奨: ACTIVE→FINALIZING→IDLEまたはFAILEDの遷移を明示し、失敗時のrecoverable stateを定義する。

**D-04 [P2 / 確認済み] close後にwrapper stateがterminalにならない**
- `close()`はengine.closeだけで、active/resampler/queue/final mappingを明示的に無効化しない。CLOSED後のfeed/finish/statsの挙動を統一する。

**D-05 [P2 / 確認済み] updateイベントのsegment紐付けがrounded wall-clock timestamp依存**
- `_finals`はunix timestampを小数3桁へ丸めてkey化する。短いsegment・近接segmentで衝突し得る。
- 推奨: stream_generation + monotonic segment_idをC ABIから発行し、timestampは表示値として扱う。

**D-06 [P3 / 確認済み] final mappingとfinal textを二重保持**
- `_finals`と`_final_text`のindex管理を同じevent IDから導出できる構造にし、同期ずれと不要な保持を避ける。

**D-07 [P2 / 設計] Pythonとnative pipelineの責務重複**
- Python pipeline、NativeStreamingAsr、C++ Engineがdecode・diarization・text processing・event conversionの一部を共有/分担する。
- 推奨: production engineを一つの責任境界に置き、Python reference/evaluationはadapterとして明示。parity testは契約別に分ける。

### E. VAD・segmentation・PCM buffer・multichannel

**E-01 [P2 / 確認済み] PCM ringのfront erase**
- 対象: `engine_impl.hpp:PcmRingNative`, `pipeline/ring.py:PcmRing`
- 古いPCMをvector/list先頭から削る経路は保持データの移動を発生させる。
- 推奨: circular bufferまたはabsolute-index deque。View lifetimeを明示し、Slice copyを必要な箇所だけにする。

**E-02 [P2 / 確認済み] channel analysisでbuffer append/eraseと一時vectorが多い**
- 対象: `src/engine_channels.cpp`
- auto mode判定、conditioning、gatingでchannel別vectorを構築し、historyを先頭eraseする経路がある。
- 推奨: bounded ring / preallocated scratchを導入し、channel count × chunk sizeのallocationを抑える。

**E-03 [P2 / 要再現] multi-channel入力のdimension・layout・rate境界**
- C ABIとPython wrapperでchannel数、plane長、null channel、frame数、interleaved/planar契約を同じvalidationにする。逆相・異なる長さ・欠落channelのfixtureが必要。

**E-04 [P2 / 設計] VAD・cut・partial・finalの状態所有者を明確化**
- 1つのEngine内部状態を複数処理段が共有する。stream state、per-channel state、commit cursorを分離し、各stageが変更できるcursorを限定する。

### F. ASR decode・language routing・rescue

**F-01 [P2 / 性能] final一件に複数回の完全decodeが発生し得る**
- 対象: `src/engine_decode.cpp`
- speaker split、language routing、head restore/hole rescue、correction re-decode等が重なると同一音声範囲を再推論する。
- 推奨: job単位のdecode budgetとtraceを導入し、理由・入力区間・モデル・wall time・採否を記録する。品質改善を確認できない再decodeは実施しない。

**F-02 [P2 / 性能] language routingが認識器をserial scan**
- 多言語認識器が増えるほど1 final当たりの追加推論コストが線形増加する。
- 推奨:軽量route判定、候補top-k、confidence gateを先に行い、full decodeを絞る。accuracy/latencyのParetoで評価する。

**F-03 [P2 / 性能] speaker splitでcontext・piece PCMを複製**
- split contextの連結、piece別vector、tokens/timesを複数生成する。
- 推奨: immutable PCM span + offsetで渡し、所有権が必要なstageだけcopyする。

**F-04 [P2 / 観測性] rescue decisionの理由が分散**
- rescueがいつ何回発動し、どの区間を回復したかを一つのtraceで確認しづらい。
- 推奨: decode attempt IDと親job ID、reason code、input range、result diff、costを構造化ログへ集約する。

**F-05 [P3 / 性能] 同じframe energy/RMSを複数stageで計算**
- 共通frame metricsを一度計算して、VAD/cut/gap diagnosticsが共有できるかprofileする。CPU比率が小さければ変更しない。

### G. Parallel finalization・threading

**G-01 [P1相当 / 設計] queue上限がjob件数で、保持PCM量を制限しない**
- 対象: `FinalizeQueue`, `pipeline/jobs.py`
- max_pending job countでは長時間audio jobの実メモリ上限を保証できない。
- 推奨: pending_samples/bytesのhard cap、最大単一job長、producer backpressure timeoutを導入。件数上限は補助制約として残す。

**G-02 [P2 / 要再現] Submit/Stop/Configure/WaitIdleの競合**
- stop時にqueued/inflight/pool queueがどの順で完了するか、再start可能性、failure後のsubmitをstress/fault injectionで確認する。

**G-03 [P2 / 確認済み経路・要設計] worker thread自己停止時にdetach**
- 対象: `src/finalize_queue.cpp:Stop`
- worker自身からStopされた場合detachする経路があり、owner破棄後にworkerがthisへアクセスしないことの証明が必要。
- 推奨: self-stopを禁止/dispatchし、owner lifetimeとthread joinを明示したshutdown protocolにする。detachを安全策として使わない。

**G-04 [P2 / 設計] predecodeとordered finalizeの所有権が分かれる**
- audio、before-context、predecode結果が複数shared_ptrを介してqueue間を移動する。
- 推奨: immutable FinalJob envelopeに入力・時間軸・generation・cancel tokenを集約し、decode結果だけを別所有にする。

**G-05 [P2 / 要再現] worker failure時のpending job cancel/drain**
- 最初の例外をstickyにする設計は妥当だが、残りjobの完了通知、memory release、consumer unblockをfault injectionで確認する。

### H. Diarization・speaker identity・voiceprint

**H-01 [P1 / CI確認] native diarizationで想定2 speakerに対し3 speaker**
- 既存nightly #157で2件、expected 2 / observed 3を確認。直近runのモデルsuiteは未完了/取消を含み、解消確認はできていない。
- 推奨: segment assignment、embedding distance、cluster create/merge、reset generationをfixture単位で記録し、Python referenceと比較する。

**H-02 [P2 / 性能] relabelのAHC探索・pair scanが高コスト**
- 対象: `diarization/relabel.py`, `src/diarization_relabel.cpp`
- micro-cluster数が増えるとpairwise similarity更新とalive/group探索が増大する。
- 推奨: top candidate cache、priority queue、incremental merge、候補制限を比較。決定性とDERを同時評価する。

**H-03 [P2 / 確認済み] relabelで全embeddingをstack/copy**
- 推奨: view/contiguous matrixの再利用、incremental centroid更新を検討。ただしembedding lifetimeとthread ownershipを明示する。

**H-04 [P2 / 性能] speaker interval lookupが全件走査**
- Python relabelとTranscriptStore speaker resolutionでsegmentごとに全relabelを走査する経路がある。
- 推奨: speaker IDごとの時刻順interval indexを構築し、二分探索/interval treeを使う。

**H-05 [P2 / 設計] live relabel計算と音声push threadの結合**
- 推奨: snapshotをimmutableに渡してworker側で計算し、generation/version一致時だけ適用する。遅延と順序の契約が必要。

**H-06 [P2 / CI確認] plaintext voiceprint migrationのread-lock race**
- 対象: `src/voiceprint_db.cpp`
- plaintext snapshotをlock前に読み、lock後にその古いsnapshotを暗号化保存するため、競合writerの更新を失う可能性。
- 推奨: lock取得後に再読込し、そのsnapshotをmigrationする。multi-process race testを追加。

**H-07 [P2 / セキュリティ] key file作成・読み込みのTOCTOU / partial write**
- 推奨: atomic create、permissions、fsync、既存keyの同時作成競合、途中失敗時のrollbackを検証する。

**H-08 [P2 / セキュリティ] decrypted bytes / key materialのメモリ寿命**
- sensitive bufferのwipe有無とcopy経路を監査する。allocator・string/vectorコピーを含むため単一wipeだけでは不十分。

**H-09 [P2 / 性能] voiceprint store change detectionが全ファイルread/hash**
- 差分頻度・ファイルサイズを計測し、mtime/size + content digestの適切なキャッシュ、lock下のrevisionで重複readを避ける。

### I. Text processing・normalization・correction

**I-01 [P2 / アーキテクチャ] text pipelineの順序・責務がEngine内に分散**
- raw ASR、normalization、numeral conversion、punctuation、dictionary/homophone、correction、speaker attributionが異なる場所で実行される。
- 推奨: immutable TextCandidate → NormalizedText → CorrectedText → CommittedSegmentの型を設け、stage順序と適用根拠を明示する。

**I-02 [P2 / 整合性] native JSONのraw textとnormalized textの意味が他形式と異なる**
- JSON exportがraw/normalizedを別フィールドで持つ一方、SRT/VTT/TXTは別の本文選択をする。利用者にとって「transcript text」の定義がformat依存になる。
- 推奨: canonical_textを明示し、raw_text/normalized_textは監査用に保持する。各formatの選択をAPI docsに明記する。

**I-03 [P2 / 要再現] correction/normalized eventをTranscriptStoreが反映する契約**
- Stage 2 R-06ではfinal後のnormalized eventをTranscriptStoreが無視し、export本文がrawのまま残る現在挙動をcharacterizeした。
- Storeがfinal-onlyなら契約を明記。全event collectorならsegment IDでupdateを適用し、suggestionとapplied correctionを区別する。

**I-04 [P2 / 性能] text correction re-decodeの二重推論**
- correction workerはASR結果の再確認を行うため、元decodeと合算したcostで評価する。queue backlog時のdegrade条件、最大試行回数、latency budgetを明示する。

### J. Transcript・session audio・archive・persistence

**J-01 [P2 / 性能] session WAV exportで全timelineを二重保持**
- 対象: `src/session_audio.cpp:SaveBytes/WriteWav`
- PCMからWAV bytesを組み立て、さらにfile write用bufferを持つ経路でpeak memoryが増える。
- 推奨: headerを先に書き、chunkごとにPCMをwriteする。必要な場合だけsnapshotを取る。

**J-02 [P2 / contention] session audio serializationがmutexを長時間保持**
- 推奨: immutable snapshotまたはchunk ownership transferを使い、lock holdを短縮する。snapshot自体のcopy costを計測する。

**J-03 [P2 / 要再現] session/archive restoreのsemantic validationと整数overflow**
- segment time range、audio frames/channels/rate、byte count、offset、version、最大サイズを検証する。fuzz + truncated archive + huge integerを試験する。

**J-04 [P2 / 性能] transcript JSONを小string連結で生成**
- 対象: `src/transcript.cpp`, Python `TranscriptStore.to_json`
- per-character/per-field string temporaryと再allocationが増える。
- 推奨: reserve済みbuffer/stream writer/JSON writerを使い、escape処理を共通化する。

**J-05 [P2 / correctness] text editが最大overlapだけでsegment選択**
- 同率・短いsegment・境界一致時の曖昧さを拒否するか、明示的なtie-break contractを持つ。

**J-06 [P2 / durability] POSIX atomic rename後のdirectory fsyncがない**
- file fsync + renameだけでは突然の電源断時のrename durabilityが保証されないfilesystemがある。directory fsyncを検討する。

### K. C ABI・ctypes・callback

**K-01 [P2 / 性能] interleaved PCM APIがchannel planeを毎回多重確保**
- 対象: `src/c_api.cpp`
- interleavedからchannel vectorsを組み立てる経路でper-call allocation/copyが増える。
- 推奨: Engineがinterleavedを直接受けるか、再利用scratch bufferを使う。ABIのlayout/strideを明文化する。

**K-02 [P2 / robustness] stats JSONの固定長stack buffer**
- 長いoption/model path/diagnosticでbuffer上限に達したときのtruncate/error contractを検証する。caller-buffer APIのrequired-size再試行を標準化する。

**K-03 [P2 / lifecycle] callback内destroyのhandle lifetime**
- callback内のmutating callを拒否する設計と、destroy時のengine lifetime/intentional leak pathを区別して文書化する。callback self-destroyのstress testが必要。

**K-04 [P3 / cleanup] include重複・C API translation unitへの責務集中**
- C ABI wrapper、storage、audio decode、archive、settingsを別translation unitへ分け、include/compile fan-outを抑える。

### L. Evaluation・diagnostics・CI・quality gates

**L-01 [P1 / CI確認] Smoke build failureにより追加Python repro testsへ到達しない**
- #579はno-sherpa `LangModel::rec` compile error。#580はrunner shutdown/exit 143で完了せず。したがって追加したR-01〜R-06のActions実行PASSは未確認。
- テストファイルが存在することと、CIで実行されたことを区別する。

**L-02 [P2 / CI確認] corpus fallback testsのoptional dependency不足**
- 既存nightlyでpyarrow missingによる失敗を確認。test/eval extraのdependency contractを整理する。

**L-03 [P2 / テスト設計] failure injectionが不足**
- decoder partial failure、native return metadata corruption、finish timeout、queue worker exception、store lock contention、archive truncationを独立したfault-injection suiteにする。

**L-04 [P2 / テスト設計] parity testを契約単位へ分解**
- Python/native transcript equalityだけでなく、event order、segment identity、timestamps、channel layout、normalized update、speaker relabel、resampler sample countを別々に比較する。

**L-05 [P2 / performance gate] RTF単独では最適化の副作用を見落とす**
- p50/p95 final latency、partial latency、queue wait、peak RSS、pending PCM bytes、decode attempts/final、DER/CER、dropped samplesを同じrunに記録する。

## 4. 冗長コード・共通化候補一覧

| 領域 | 冗長/重複 | 推奨 |
|---|---|---|
| PCM ring | Python/C++で別実装、front erase | absolute-index ringの共通契約と同等テスト |
| Resampler | polyphase/linear/streamingの品質差 | 明示quality mode + flush contract |
| Decode | speaker split/language/rescueで同一範囲を再decode | decode attempt cache/budget。ただしcontext条件別にkey化 |
| Channel path | vector insert/erase/plane copy | reusable scratch / direct view |
| Transcript | JSON escape/format assemblyが複数実装 | canonical segment model + writer |
| Speaker lookup | relabel interval全件走査 | time-indexed interval map |
| Lifecycle | wrapper/native/queueで別々のactive/stop state | generation付きstate machine |
| Config | schema/options dump/typed coercionの境界が複数 | schemaをsource of truthにし、生成物とruntime validationを照合 |
| Error handling | 未検出・load failure・runtime failureの広い例外丸め | typed error taxonomy |
| CI build | ABI shellとproduction build/testの目的混在 | compile matrix / unit / model suiteを独立job化 |

## 5. 推奨実装順序

### Gate 0: 現行CIの赤を解消
1. sherpa-disabled buildをコンパイル可能にする。
2. diarization speaker count不一致を原因分類する。
3. 48kHz streaming update eventの欠落をevent traceで切り分ける。
4. pyarrow dependencyをtest/eval extraで明示する。

### Gate 1: データ欠落と入力契約
1. int16 byte carry、WAV strict/repair、Media Foundation sample failure。
2. sample rate・channel layout・NaN/Inf・decoder metadata validation。
3. Resampler process/flush/latency/timebase contract。

### Gate 2: lifecycle・並列性
1. Transcriber lifecycle state machine。
2. FinalizeQueue sample/byte budget、stop/submit/failure/cancel semantics。
3. callback and native handle lifetime。
4. segment identityをmonotonic ID化。

### Gate 3: 精度を維持した性能改善
1. decode attempt traceとbudget、重複decodeを削減。
2. PCM ring/channel scratch allocationを改善。
3. diarization AHC/interval lookupを改善。
4. session audio / transcript serializationをstreaming化。

### Gate 4: architecture cleanup
1. Engine stateとfeature interfaceの分割。
2. Python/native役割境界の明確化。
3. canonical transcript/event model。
4. error taxonomyと診断trace統一。

## 6. 実装時の必須検証ゲート

- 変更前後のgolden event stream parity（wall-clock fieldsを除外して比較）。
- CER / DER / speaker count / channel-specific quality。
- RTFだけでなくp50/p95 final latency、partial latency、queue wait、peak RSS。
- chunk partition parity、final flush sample count、time offset。
- TSan、ASan、UBSan、Windows DLL/Media Foundation integration。
- archive fuzz/truncation、multi-process store migration race。
- sherpa有/無のfull compile matrix、C ABI symbol/ctypes signature check。
- テストがCIで実行されたかをjob logで確認し、runner cancellationをPASSと扱わない。

## 7. 変更範囲監査

本コミットで追加するのは本書のみ。既存の再現テストおよびレビュー報告書は変更しない。

変更しないもの:
- `src/**`
- `include/**`
- `python/sherpa_embed_asr/**`
- 既存・追加のテストコード
- `CMakeLists.txt`、workflow、package metadata
- モデル、fixture、配布物

**本書はレビューと実装計画の整理であり、コード修正・性能改善を実施したものではない。**

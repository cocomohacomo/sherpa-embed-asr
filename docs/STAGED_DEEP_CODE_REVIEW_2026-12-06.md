# 段階別・追加ディープコードレビュー (2026-12-06)

対象: `cocomohacomo/sherpa-embed-asr`  
基準ブランチ: `main`  
基準 HEAD: `4820f2c107a5177210a21653bb07babd1a31f5be`  
レビュー方式: ソースコード静的追跡。実行環境を伴う再現試験・ベンチマークは本レビューでは未実施。  
変更範囲: 本報告書のみ。本体コード、テスト、ビルド設定、モデル、配布物は変更しない。

## 1. レビューの読み方

- **確認済み**: ソースの制御フロー・データ処理から問題または明確な冗長性を確認できた。
- **要再現**: リスクのある経路を確認したが、実データ・OS・スケジューリング条件での再現が必要。
- **設計提案**: 現時点で不具合とは断定せず、性能・保守性・障害分離を改善する候補。
- 優先度 P1 はデータ欠落・Windows配布など実運用に影響する可能性が高い項目、P2 は状態整合性・性能・堅牢性、P3 は保守性・軽微な冗長性を示す。

前回の `CODE_REVIEW_2026-12-06.md` および `DEEP_CODE_REVIEW_2026-12-06.md` の指摘は再掲せず、今回の追加観点と段階間の接続不整合を中心に記録する。

---

## 2. Stage A: 入力境界・音声デコード・サンプル形式

### A-01 [P1 / 確認済み] WAVフォールバックが不完全フレームを黙って切り捨てる
- 対象: `python/sherpa_embed_asr/audio_io.py:read_wav`
- `usable = len(raw) - len(raw) % (sw * ch)` で末尾の不完全フレームを除去し、そのまま正常なPCMとして返す。
- docstring/commentは切り詰めデータがreshape失敗すると説明しているが、実装はreshape前に切り捨てているため、破損ファイルが成功扱いになる。
- 影響: 最終フレームの音声が無通知で欠落する。入力破損・転送途中のファイルを正常音声として評価する可能性がある。
- 推奨: strictモードでは不完全フレームをエラーにする。互換性のためrepairモードを残す場合も、切り捨てバイト数を診断情報に出す。空データ・不正ヘッダー・0Hzも一貫して拒否する。
- 追加テスト: 8/16/24/32bit × mono/stereoでフレーム途中切断、ヘッダーだけ、データ長0、宣言長と実データ長の不一致。

### A-02 [P1 / 確認済み・前回指摘の再確認] raw int16 bytesの奇数バイト境界
- 対象: `python/sherpa_embed_asr/api.py:to_float32`, `Transcriber.feed`
- bytes入力を `len(raw) - len(raw) % 2` までしか変換しない。ストリーミングfeedが各chunkを独立変換するため、奇数バイトのchunk境界では末尾1バイトが失われ、次chunkの先頭バイトと本来のint16サンプルを再構成できない。
- 推奨: bytes入力専用の1バイトcarryをストリーム状態に持たせ、次chunkと結合してからint16化する。finish時にcarryが残れば明示的な入力エラーとする。ndarray入力にはcarryを適用しない。
- 追加テスト: 1サンプルを全ての可能なバイト分割で投入し、単一buffer入力とのbit-identical parityを検証。

### A-03 [P2 / 確認済み] sample_rate=0が既定値に化ける
- 対象: `api.py:load_audio`, `Transcriber.feed`
- `sample_rate or SAMPLE_RATE` のため、明示的な0が「未指定」と同じ扱いになり16kHzに置換される。
- 影響: 呼び出し側の設定ミスが検出されず、音声速度・時間軸の誤りとして下流へ伝播する。
- 推奨: `None` のみを未指定として扱い、0・負数を入力境界で拒否する。rate validationを`_begin()`より先に行う。

### A-04 [P2 / 確認済み] native decoderの失敗がfallbackで隠れる
- 対象: `audio_io.py:_decoder`, `read_audio`
- `_decoder()` はライブラリ探索・ロードなどの例外を広く捕捉してNoneを返す。ライブラリが見つかったが依存DLL不足・ABI不整合・初期化エラーの場合も、native decoder未導入と同じ経路になり、WAV fallbackに進む。
- 影響: FLAC/MP3等の非WAVで本来のロードエラーが見えず、別の「読めない形式」エラーに化ける。障害原因の診断が困難。
- 推奨: 「ライブラリ未検出」と「検出後ロード失敗」を別状態にする。fallback可能なのは未検出時だけとし、ロード失敗は元例外を保持して返す。

### A-05 [P2 / 設計提案] ファイルデコードの一時メモリが重複
- 対象: `audio_io.py:decode_audio`
- bytes入力は `bytes(source)`、続けて `ctypes.create_string_buffer(raw, len(raw))` を作るため、入力ファイル全体のコピーが重なる。native出力は所有権移譲後にzero-copy viewを作るが、入力側はzero-copyではない。
- 影響: 長時間音声・高サンプルレート・複数チャンネルのファイルでピークRSSが増える。
- 推奨: bytes-likeが連続bufferならmemoryview/ctypes.from_bufferを使い、C APIのconst入力契約を確認してコピーを最小化する。ファイルpath入力を優先し、メモリ入力の最大サイズを明示する。
- 注意: 呼び出し元bufferの寿命をC++処理完了まで保持できることが前提。

### A-06 [P2 / 要再現] decoder戻り値のメタデータ検証
- 対象: `audio_io.py:decode_audio`
- 成功コード後にframes/channels/sample_rateの正値・上限を検証せず、channelsはreshape時に`max(1, channels)`へ置換している。
- 推奨: C ABI境界でframes >= 0、channelsがサポート範囲、sample_rate > 0、積のoverflow/上限を検証し、不正メタデータをdecoder errorとして扱う。
- 追加テスト: fault-injectionで0 channels、0Hz、巨大frames、null buffer、成功コード＋不整合出力を返す。

### A-07 [P2 / 設計提案] チャンネル平均の一貫性
- 対象: `read_wav`, `read_audio`, `api.py:to_float32`
- 複数チャンネルを単純平均する経路が複数ある。逆相・片チャンネルのみの発話・ノイズ差がある素材では平均により音声が減衰/相殺する。
- 推奨: 既存のnative channel analysis/conditioningと役割を分け、単純平均は明示的なfallbackとして扱う。ファイル読込で自動チャンネル選択・mixを行う場合は、その選択結果をstatsに残す。
- 追加テスト: 同相/逆相、片側無音、片側ノイズ、左右レベル差、3ch/5.1chのfixture。

---

## 3. Stage B: リサンプリング・チャンク境界・時間軸

### B-01 [P1相当 / 前回指摘の再確認] streaming resamplerに明示的flushがない
- 対象: `audio_io.py:Resampler`
- `__call__` は過去の末尾サンプルを保持して次chunkの補間に使うが、ストリーム終端でフィルタ遅延・補間位置を確定するflush APIがない。
- 影響: 終端の出力サンプル数とgroup delayの契約が曖昧。単一ファイル変換とchunk streamingで終端が一致しない可能性。
- 推奨: `process` / `flush` の二段APIにし、出力サンプル数・delay補正・padding方針を仕様化する。44.1/48/32/22.05kHzで全chunk partition parityをgolden化する。

### B-02 [P2 / 確認済み] 高品質filterのchunk毎畳み込みが一時配列を多く作る
- 対象: `audio_io.py:Resampler.__call__`
- 毎chunkで`np.concatenate([_hist, x])`、`np.convolve`、`np.concatenate([_last, x])`、`np.arange`、`np.interp`を実行する。filter tap数は比率に依存し、入力レートが高いほど増える。
- 影響: 10〜100msの小chunkではPython/Numpy呼び出しと一時配列生成の比率が高くなる。
- 推奨: stateful polyphase実装、またはnative rational phase accumulatorへ寄せる。tap数・遅延・CPU・最大一時メモリを計測してから切り替える。

### B-03 [P2 / 設計提案] resample関数群の品質差が呼び出し側から見えにくい
- 対象: `resample`, `resample_linear`, `Resampler`
- `resample`はSciPy polyphaseがあれば高品質、なければlinearへfallback。別にanti-aliased streaming Resamplerが存在し、同じ「resample」でも環境依存で品質が変わる。
- 推奨: API名または明示オプションで品質モードを区別し、評価・本番経路でfallbackを黙認しない。metricsにresampler implementation名を記録する。

---

## 4. Stage C: Python API・状態遷移・並列finalizer

### C-01 [P2 / 確認済み・前回指摘の再確認] 入力検証前にstream stateを開始
- 対象: `api.py:Transcriber.feed`
- inactive時に`_begin()`を呼んでからsample-rate変更/validationを行う。rate不正・同一stream内rate変更で例外になった場合、active状態だけが残る経路がある。
- 推奨: 全引数・dtype・shape・rateを副作用前に検証し、stream開始をatomicに行う。

### C-02 [P2 / 確認済み・前回指摘の再確認] transcribe例外時にnative streamが残留
- 対象: `api.py:Transcriber.transcribe`
- finallyでpartial設定とqueueing flagは戻すが、例外発生時にnative engineのflush/reset/abortを保証しない。
- 推奨: 明示的なstream lifecycle enum（IDLE/ACTIVE/FINALIZING/FAILED/CLOSED）とabort/reset処理を導入し、例外時に次回呼び出しが古いstreamを再利用しないようにする。

### C-03 [P2 / 確認済み] closeがstream lifecycleと独立している
- 対象: `api.py:Transcriber.close`
- `close()`はnative engineを閉じるが、Transcriber側の`_active`、resampler、event queue、final mappingを明示的に終端状態へ遷移させない。
- 影響: close後のfeed/finish、closeとcallbackの競合時に、Python wrapperの状態とnative handleの状態が異なる。
- 推奨: CLOSEDをterminal stateにし、close後の全public operationを一貫した例外にする。closeはidempotentのまま、active streamの破棄/flush方針を明記する。

### C-04 [P2 / 確認済み] final eventの識別が丸めたwall-clock timestamp依存
- 対象: `api.py:Transcriber._finals`, `_segment_of`
- `(t0_unix, t1_unix)`を小数3桁に丸めてsegment IDの代わりにしている。短いfinalや同時刻に近いfinalでキーが衝突すると、後着updateが別segmentに結び付く可能性。
- 推奨: C ABIにstream generation + monotonic segment_idを追加し、final/update/relabelをそのIDで結び付ける。timestampは表示属性に限定する。

### C-05 [P2 / 設計提案] finalizerの件数上限は音声メモリ上限ではない
- 対象: `pipeline/jobs.py:_ParallelFinalizer`
- `max_pending`はjob数で制限する。pending_audioは計測されるが、submitのback-pressure判定には使われない。
- 影響: 長いjobが同時に複数滞留すると、job数が上限内でもPCM保持量が大きくなる。
- 推奨: `max_pending_samples`またはbyte budgetを導入し、job数と保持音声量の両方で制限する。spill開始条件と同期する。

### C-06 [P2 / 要再現] finalizerのclose/submit競合
- 対象: `pipeline/jobs.py:_ParallelFinalizer.submit`, `close`
- `_closed`確認とpending加算/queue投入、closeによるsentinel投入が同一lockで直列化されていない。
- 影響: submit/closeが異なるthreadから同時に呼ばれると、sentinelの後にjobが投入されlabel threadが終了済みとなり、pendingが完了しない可能性。
- 推奨: closed check・pending更新・queue投入とcloseのsentinel投入を同一Condition下で順序保証する。thread-safety契約をpublic APIに明記。
- 追加テスト: submitとcloseをbarrier同期させたstress testを数千回実行。

### C-07 [P2 / 設計提案] finalizerのfailure時に未実行futureのキャンセル戦略がない
- 対象: `pipeline/jobs.py:_label_loop`, `_emit_loop`
- あるjobのanalysis/label失敗後もsegment_futureや同一job内のpiece futureが実行される可能性がある。zero-loss方針は理解できるが、失敗後の高コストdecode継続が明確に定義されていない。
- 推奨: 失敗種別を「データを保持してemit可能」「streamを破棄すべき」に分類する。破棄可能な未開始futureだけcancelし、既に実行中の処理はjoinする。zero-loss要件とCPU節約の優先順位を仕様化。

### C-08 [P3 / 確認済み] event final mappingとfinal text listの二重保持
- 対象: `api.py:Transcriber`
- `_final_text`はsegment数のカウント用途に近く、実際の本文は`_finals`とnative transcriptから別管理される。重複保持の必要性・寿命が明確でない。
- 推奨: segment counterを単一のmonotonic整数にし、不要なtext配列を廃止するか、再同期用途をコメントとテストで明確にする。

---

## 5. Stage D: 話者分離・再クラスタリング

### D-01 [P2 / 確認済み] relabelの全件vector stackが不要な追加メモリを使う
- 対象: `python/sherpa_embed_asr/diarization/relabel.py:_relabel_assign`
- `relabel()`で`X = np.stack([...])`を構築して渡すが、`_relabel_assign`内では`X.shape[1]`以外にXの値を使用しない。元の`vec`リストと`groups`も保持されている。
- 影響: 全履歴embeddingを一度にstackする余分なメモリとコピーが発生する。
- 推奨: embedding dimensionを整数で渡し、X全体のstackを削除する。大規模sessionほど効果がある。

### D-02 [P2 / 設計提案] average-linkage AHCの探索がmicro-cluster数に対して高コスト
- 対象: `relabel.py:_relabel_merge`, `_relabel_merge_k`
- 初期similarity matrixは行列積で作るが、各merge iterationでalive全組合せをPython loopで走査する。micro-cluster数mに対し探索部分は概ねO(m^3)。
- 影響: 長時間会議・話者の細分化でrelabelが重くなり、live_relabel時は音声処理のtail latencyに影響する可能性。
- 推奨: 優先度付き候補heap、nearest-neighbor chain、更新可能な最大類似度構造などを比較する。既存アルゴリズムのtie-break・bit parityをgolden化してから最適化する。
- 追加計測: m=32/64/128/256/512でrelabel wall time、peak RSS、クラスタ一致率。

### D-03 [P2 / 確認済み] Python relabelとTranscriptStoreのspeaker解決が全件走査
- 対象: `diarization/relabel.py`, `transcript.py:TranscriptStore.speaker_of`
- speaker_ofは各segmentごとにrelabel全件を走査する。segment数N、relabel piece数Rでexport時にO(NR)となる。
- 影響: 長時間会議でJSON/SRT/TXT出力・speaker一覧取得が遅くなる。
- 推奨: relabelを時間順に保持し、interval indexまたはsweep-lineでsegment群へ一括割当する。重複区間のtie-break規則を仕様化。

### D-04 [P2 / 要再現] soft-cap merge後のspeaker identityと履歴参照の整合性
- 対象: `diarization/online.py:_enforce_soft_cap`
- victimをnearest prototypeへmergeし、prototype listから除去する。履歴・既発行イベント・ユーザーlabelとのidentity統合は後続relabel/rename経路に依存する。
- 推奨: prototype mergeを単一のidentity remap eventとして表し、履歴、live state、voiceprint、transcript、LLM contextの全参照が同一mapで更新されることをproperty testで確認する。

### D-05 [P2 / 設計提案] live relabelの計算が音声処理threadに直結
- 対象: `diarization/online.py:maybe_live_relabel`, native `Engine::FinalizeAudio`
- 定期relabelは全履歴を対象とする。live relabelの頻度を下げるだけでは長時間時の一回あたり計算量が増え続ける。
- 推奨: snapshot + background relabel + generation-checked applyを検討。適用時に新しいfinalが到着しても古いsnapshot結果で新stateを上書きしないようgenerationを検証する。

---

## 6. Stage E: final decode・テキスト後処理・イベント確定

### E-01 [P2 / 設計提案] finalのdecode回数をjob単位で予算化する
- 対象: `src/engine_finalize.cpp:FinalizeAudio`, `EmitFinal`
- segment_decode、predecode、speaker piece split、created speaker retraction等の条件により、whole decode・piece decode・correction re-decodeが別経路で走る。
- 推奨: finalごとにdecode trace IDを付け、base/segment/speaker-piece/rescue/correctionの実行回数、理由、wall time、採用結果を集計する。再decode予算と停止条件を設定し、同じ音声範囲を重複認識する条件を可視化する。

### E-02 [P2 / 確認済み] JSON exportのtextとnormalizedの意味が他形式と異なる
- 対象: `src/transcript.cpp:TranscriptNative::Json`
- `Shown()`はnormalizedがあればそれを表示本文として選ぶ。SRT/VTT/TXTはShownを使うが、JSONは`"text": s.text`を出力し、normalizedを別フィールドとして追加する。
- 影響: JSON利用側がtextを本文として読むと、SRT/TXTと異なる旧本文になる。Python APIの`Transcriber._transcript`はnormalizedを優先するため、C ABI直接利用者とPython利用者で結果が異なる。
- 推奨: schemaを明示し、`text`を常に表示本文にするか、`raw_text`と`normalized_text`に分ける。後方互換が必要ならversionを上げ、移行期間の意味をdocsに明記する。
- 追加テスト: final → normalized → edit → exportの順で全formatの本文一致を検証。

### E-03 [P2 / 設計提案] TranscriptNativeのexport lock保持時間
- 対象: `src/transcript.cpp:TranscriptNative::Export`
- mutexを保持したまま全文JSON/SRT/VTT/TXTの文字列構築・escaping・speaker照合を行う。
- 影響: 長いsessionのexport中にfinal追加・正文化・speaker relabelが待たされる。
- 推奨: lock内で必要なimmutable snapshotをcopyし、文字列生成はlock外で行う。コピーコストとlock waitを計測する。

### E-04 [P2 / 確認済み] transcript JSON生成が文字単位で小stringを生成
- 対象: `src/transcript.cpp:TranscriptNative::Json`
- char timestampの各要素で`std::u32string(1, c)`、`U32ToUtf8`、連結を繰り返す。segment/char数に比例して一時stringと再allocationが増える。
- 推奨: UTF-8変換先をreserveした単一writerに直接appendし、JsonQuoteのappend版を共通化する。JSON出力のgolden byte parityを維持する。

### E-05 [P2 / 確認済み] TranscriptStore exportのspeaker照合が二重ループ
- 対象: `python/sherpa_embed_asr/transcript.py:TranscriptStore.speaker_of`
- D-03と同様に、各segmentで全relabelを走査する。Python exportもnative export同様にsession長に応じて増大する。
- 推奨: native/Pythonで共通のinterval matching semanticsを定義し、一括解決結果をcacheする。relabel更新時にgenerationを更新してcache invalidationする。

### E-06 [P2 / 要再現] TranscriptStoreのnormalized event取り込み契約
- 対象: `python/sherpa_embed_asr/transcript.py:TranscriptStore.add_event`
- このstoreはfinalとspeaker_relabelを扱う設計で、normalized/correction/edit系eventで既存segment本文を更新する処理がない。
- 影響: Python側storeをnative event streamの全イベントに対する唯一のtranscript sourceとして使うと、最終本文とexport結果が乖離する可能性。
- 推奨: normalized/edit eventのsegment IDを受け取り、本文・文字時刻・raw textを別属性で更新する。native/Python parity testを追加する。

---

## 7. Stage F: C ABI・ctypes・Windowsローダー

### F-01 [P1 / 確認済み] Windows DLL search directory handleを保持していない
- 対象: `python/sherpa_embed_asr/native_abi.py:load_library`
- `os.add_dll_directory(str(d))`の戻り値を保存せず破棄している。Windowsでは戻り値のhandleが生存している間だけ追加ディレクトリが有効になるため、参照を保持しない場合、依存DLL探索パスが早期に解除される可能性がある。
- 影響: sherpa-onnx/onnxruntime等の依存DLLを別ディレクトリに配置した配布環境で、ロードが不安定または失敗する。
- 推奨: DLL directory handleをmodule-level registryに保持し、CDLLと同じ寿命で解放する。重複pathは一度だけ登録する。
- 追加テスト: subprocessで一時DLL依存関係を作り、handle保持あり/なしの挙動をWindows CIで検証。標準配置・SHERPA_EMBED_ASR_DLL_DIRS・SHERPA_ONNX_ROOTの各ケースを含める。

### F-02 [P2 / 確認済み] interleaved PCM APIが毎回channel planeを多重確保
- 対象: `src/c_api.cpp:asr_engine_push_pcm_interleaved`
- 1回のpushごとに`vector<vector<float>>`をchannel数分作り、各planeを別allocationし、さらにpointer vectorを作ってdeinterleaveする。
- 影響: 低遅延の小chunk streamingでallocator負荷とcopy負荷が増える。入力chunk毎にchannel数分のallocationが発生。
- 推奨: Engine内部に再利用scratchを置く、単一flat buffer + channel strideを受ける内部APIを作る、または入力変換を呼び出し側に委ねる。thread-safetyと再入禁止契約を守る。

### F-03 [P2 / 確認済み] callback内destroyはengineを意図的にleakする
- 対象: `src/c_api.cpp:asr_engine_destroy`
- callback threadからdestroyが呼ばれた場合、stack use-after-free回避のためdeleteせずreturnする。安全側の設計だが、呼び出し側には破棄が完了しなかったことを返すAPIがない。
- 影響: callbackから誤ってdestroyするとengineとモデル資源が永久に残る。void関数なので呼び出し側が失敗を検知できない。
- 推奨: callback内destroy禁止をヘッダ/API docsで強制的に明示し、destroy要求をowner threadへpostするdeferred-destroy APIを追加する。既存ABIを壊さず新関数で提供する。

### F-04 [P2 / 確認済み] stats JSONが固定長stack buffer
- 対象: `src/c_api.cpp:asr_engine_stats_json`
- stats JSONを固定2048 byteのbufferへsnprintfし、その結果をCopyOutする。将来stats項目やprovider文字列が増えてsnprintfが切り詰めても、呼び出し側にはJSON切断が成功文字列として返る。
- 推奨: 動的string writerで構築するか、snprintf戻り値がbuffer以上なら明示エラーを返す。CopyOutのfull length契約と合わせる。

### F-05 [P3 / 確認済み] include重複とC ABIラッパーの責務集中
- 対象: `src/c_api.cpp`
- `error_code.hpp`が重複includeされ、C ABIファイルがEngine API、audio decode、storage、settings、voiceprint、text correction等の多数の責務を抱える。
- 推奨: include重複を除去し、C ABI surfaceを機能別translation unitへ分割する。公開export一覧とctypes signatureの自動照合を継続する。

---

## 8. Stage G: 永続化・session restore・セキュリティ境界

### G-01 [P2 / 要再現] transcript binary restoreの意味検証が不足
- 対象: `src/transcript.cpp:TranscriptNative::LoadBytes`
- Readerの構造上の境界検査はあるが、start/endのfinite性・順序、char timestampの範囲、未知flag bit、segment数と実用上限などのsemantic validationが限定的。
- 影響: 壊れた/改変されたsessionデータからNaNや逆転時間を含むtranscriptが復元され、後続のsort/export/overlap計算へ伝播する可能性。
- 推奨: decode後にsemantic validatorを通し、時間・文字時刻・flag・speaker ID・件数上限を検査してから状態をcommitする。失敗時は既存storeを保持する。

### G-02 [P2 / 要再現] session audio restoreの整数overflow検査
- 対象: `src/session_audio.cpp:SessionAudio::LoadBytes`
- `prev_end = s.start + static_cast<int64_t>(s.pcm.size())`等でstartとsizeの加算を行う。悪意ある/破損したデータでsigned overflowが起きないよう、加算前の上限検査が必要。
- 推奨: checked arithmeticでstart >= 0、size <= INT64_MAX - start、span count/total samplesの最大値を検証する。restoreはtemporary vectorで全検証後にswapする。

### G-03 [P2 / 前回指摘の補強] session audio serializationの二重ピークメモリ
- 対象: `src/session_audio.cpp:SaveBytes`, `WriteWav`
- SaveBytesはByteWriterに全spanを再エンコードし、WriteWavは全timeline分のdata stringを確保した後にByteWriterへ追加コピーする。
- 推奨: streaming atomic writer、WAV/RF64、immutable span snapshotでlock外serializationを採用する。メモリ上限・最大duration・空白区間の扱いを仕様化。

---

## 9. Stage H: テスト・CI・品質ゲートの改善

### H-01 [P1 / 既知CI課題との接続] production build matrixとABI shell testの責務を分離
- no-sherpa ABI shell compile failureは、テスト対象ソースのコンパイル範囲とproduction targetのfeature macro条件がずれることを示している。
- 推奨: production libraryの全translation unitをSHERPA有/無の両構成でcompileする。テスト専用source listを本体と手動同期しない。

### H-02 [P2 / 設計提案] fault-injection test suiteを独立レイヤにする
次の境界で故障を注入する:
- audio decoder: buffer取得/lock/部分読み込み失敗
- raw PCM: odd-byte chunk、途中rate変更、不正sample
- resampler: 全chunk partition、終端flush
- native loader: DLL依存欠落、directory handle寿命
- finalizer: submit/close競合、worker例外、長時間jobのbudget超過
- transcript: normalized/update/relabel順序、restore時のNaN/overflow
- voiceprint: migration競合、key file partial write、EINTR
- session audio: 大容量、空白区間、RF64境界

### H-03 [P2 / 設計提案] cross-implementation parityを契約単位で分割
- Python referenceとC++ nativeの「同じはず」を一括E2Eだけで確認すると、差異の発生段階が特定しにくい。
- 推奨: PCM/resample parity、VAD cut parity、speaker piece parity、final text parity、normalized event parity、transcript export parity、time-axis parityを個別golden化する。

### H-04 [P2 / 設計提案] performance regression gateをRTF単一指標にしない
- 推奨: decode RTF、push latency p50/p95/p99、queue wait、finalize tail、relabel wall、resampler CPU、peak RSS、allocation count、bytes copied、event delivery lagを別々に記録する。
- 低速な最終段階が全体RTFに隠れないよう、per-final stage trace IDで相関させる。

---

## 10. 推奨実施順序

### Stage 0: データ欠落・配布障害を先に止める
1. F-01 Windows DLL directory handleの保持
2. A-01 不完全WAV frameの黙示切り捨て廃止/診断化
3. A-02 raw int16 odd-byte carry
4. A-03 sample_rate明示値の厳格検証
5. A-04 native decoderロード失敗の可視化
6. 既報のMedia Foundation sample lossを含むdecoder fault-injection

### Stage 1: stream lifecycleとfinalizerの堅牢化
1. C-01〜C-03 Transcriber lifecycle統合
2. C-04 timestamp keyをstable segment IDへ置換
3. C-05 pending audio byte/sample budget
4. C-06 submit/close競合の排除
5. C-07 failure後のfuture/cancel policy

### Stage 2: 話者分離・テキスト出力のスケーラビリティ
1. D-01 不要なembedding stack削除
2. D-02 AHC高速化の比較計測
3. D-03/E-05 relabel interval index
4. E-02 JSON本文schema統一
5. E-03 transcript snapshot export
6. E-04 JSON writer allocation削減
7. E-06 normalized eventのPython store反映

### Stage 3: メモリ・RTF・アーキテクチャ
1. B-01 resampler flush契約
2. B-02 stateful polyphase/native resampler
3. A-05 decode input copy削減
4. F-02 interleaved PCM scratch再利用
5. G-03 streaming session audio serialization
6. G-01/G-02 restore semantic validation
7. E-01 per-final decode trace/budget

### Stage 4: 品質ゲートの完成
1. H-01 production object compile matrix
2. H-02 fault injection
3. H-03 Python/native parity
4. H-04 multi-dimensional performance regression

---

## 11. 総括

今回の追加レビューでは、前回の主要指摘に加えて、Windows DLL loaderの寿命管理、WAV末尾フレームの黙示切り捨て、explicit sample rateの検証、native decoderロードエラーの隠蔽、relabelの不要なembedding stack、relabel lookupの二重ループ、normalized JSONの意味差、C ABI interleaved入力の毎回allocationを抽出した。

最も優先すべきなのは、音声の一部が黙って欠落する入力境界と、Windows配布時に依存DLLを見失う可能性のあるloader境界である。その次にstream lifecycle/finalizerの競合を閉じ、最後にrelabel/export/resamplingの長時間sessionコストを削減する。

本報告はソース静的レビューであり、実行時に必ず再現することを意味しない項目は「要再現」と明記した。実装修正・テスト追加・CI実行は行っていない。

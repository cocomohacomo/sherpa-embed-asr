# 2026-12-06 レビュー指摘の再現テスト結果

対象: `cocomohacomo/sherpa-embed-asr`  
対象コード基準: `d8b7d530d1bb1bcaa707835d55c139cdad71be5d`  
テスト追加: `eacaee4a1d6b59fa81ca85218bc5e22e2f258893`  
テスト修正: `5b852663c0eee04fb5eb180ce8d3cd150390b391`  
CI portability fix: `8a644018408589861e3f3e061a6d251082a93734`  
制約: 本体コード、既存テスト、ビルド設定、モデル、配布物は変更していない。追加したのはレビュー指摘のcharacterization testのみ。

## 1. 検証方針と制限

本コミットでは、現行実装の問題挙動をテストで再現する。これらは修正後に「正しい契約」を検証するテストへ反転する前提のcharacterization testであり、問題を正しい仕様として固定するものではない。

GitHub上での実行結果が確定する前に成功扱いしない。現時点でローカルcheckoutを使った実行は行っていないため、テストの実行証拠はGitHub Actionsに限定する。

## 2. 再現テスト

追加ファイル: `python/tests/test_review_repro_20261206.py`

### R-01 [P1候補] WAV末尾の不完全PCMフレームを黙って切り捨てる

テスト: `test_truncated_wav_frame_is_silently_trimmed`

入力:
- mono / 16-bit PCM / 16kHz
- WAV headerは2フレーム (4 bytes) と宣言
- 実データは3 bytesで、最後の1 byteが欠落

現行コードは`read_wav`でframe alignmentまで切り詰め、1サンプルの正常な配列を返すことを確認する。ファイル破損を呼び出し側へ通知しない挙動を再現する。

判定: ソース上の欠落経路は明確。実テストが成功すれば、現行実装の黙示切り捨てを再現できたと判定する。意図的なrepair仕様かどうかは別途API契約の確認が必要。

### R-02 [P1] raw int16 bytesのchunk境界でサンプルが変化する

テスト: `test_odd_byte_chunk_boundary_changes_int16_sample`

入力bytes: `01 00 02`

- 一括変換: `01 00`をint16(1)として読み、末尾`02`を破棄
- 2分割変換: 最初の1 byteを破棄し、次の`00 02`をint16(512)として読む

一括入力とchunk入力で結果が一致しないことを検証する。

判定: bytesをchunk単位で変換するAPI契約ならデータ破壊に該当する。奇数byte chunkを禁止する契約がある場合は、その制約をAPI docsとvalidationで明示する必要がある。

### R-03 [P1候補] Windows DLL directory handleを保持しない

テスト: `test_add_dll_directory_handle_is_not_retained`

- Windows経路をmockで有効化
- `os.add_dll_directory`にweak-reference可能なhandleを返させる
- `ctypes.CDLL`は依存DLLロード失敗を模擬
- `load_library`が戻る前にhandleが破棄されることを確認

判定: CPythonの参照寿命に依存する挙動をmockで再現する。実Windowsで依存DLLを配置したintegration testではないため、実機のDLLロード失敗を直接証明するものではない。実Windows CIでの補完が必要。

## 3. 今回の再現対象外

以下は今回のテスト追加だけでは妥当性を確定していない。静的レビュー上の候補として残す。

- resampler終端flush / chunk partition parity
- Transcriberの例外・close・finish失敗時のnative stream lifecycle
- finalizer submit/close競合とpending audio byte budget
- relabelのAHC計算量と不要なembedding stack
- relabel interval lookupの全件走査
- native JSONのraw/normalized本文の意味差
- TranscriptStoreがnormalized/update eventを反映しない可能性
- C ABI interleaved入力のallocation回数
- session restore時のsemantic validation / integer overflow
- Media Foundation decoderのbuffer failure時の部分音声欠落

これらはそれぞれ、deterministic unit test、fault injection、race stress test、benchmark、Windows実機integration testのいずれかを追加して検証する必要がある。

## 4. CI結果

この文書作成時点では、追加テストを含む最新HEADに対するGitHub Actionsの結果は未確定。Actionsの結果を確認後、各テストについて PASS / FAIL / BLOCKED を追記する。

- Smoke: Python unittest discoveryで追加テストを実行する。
- Nightly models: 同じPython unittest discoveryに加え、native build / model-backed suiteが走る。ただし外部モデル取得やrunner停止で中断した場合、テスト自体のPASSとは扱わない。

## 5. 変更範囲監査

追加変更:
- `python/tests/test_review_repro_20261206.py`
- 本結果報告書

変更していないもの:
- `src/**`
- `include/**`
- `python/sherpa_embed_asr/**`
- 既存テスト
- `CMakeLists.txt` / workflow / package metadata
- モデル・fixture・配布物

本コミットはレビュー検証用テストと報告書のみであり、実装修正は含まない。


## 6. Stage 2: Resampler / TranscriptStore の追加再現

追加テスト: `python/tests/test_review_repro_stage2_20261206.py`

### R-04 [P2 / 境界特性] Resamplerの不規則chunk分割 parity

`test_irregular_chunk_partition_is_sample_identical`

- 48kHzの決定的な疑似PCMを、一括入力と 1 / 2 / 17 / 100 / 333 / 4347 samples の分割入力で比較する。
- 現行Resamplerがチャンク境界に依存せず同一サンプル列を返す契約を確認する。
- この項目は不具合再現ではなく、今後の修正で守るべき現行の良好な性質をcharacterizeするテスト。

### R-05 [P2 / レイテンシ特性] FIR群遅延を補償していない

`test_linear_phase_filter_group_delay_is_not_compensated`

- 48kHz入力の先頭に単位インパルスを置き、16kHz出力のピーク位置を測定する。
- 現行55-tap FIRではピークが出力9サンプル目に現れる。これは27入力サンプルの線形位相FIR群遅延に相当する。
- これは実装上の観測値であり、期待仕様として固定するものではない。遅延補償を行うか、APIがこの遅延を許容するかは音声時刻・ストリーミング契約を含めて決定が必要。

### R-06 [P2 / データ整合性] TranscriptStoreがnormalized eventを反映しない

`test_normalized_event_does_not_replace_existing_final_text`

- finalイベントで `raw text` を追加した後、同じ時刻範囲のnormalizedイベントで `normalized text` を送る。
- 現行 `TranscriptStore.add_event` は `final` と `speaker_relabel` 以外を無視するため、JSON exportが古い本文のままであることを検証する。
- Native event streamの全イベントをTranscriptStoreへ投入する利用形態では、本文とexportの不一致につながる。Storeがfinal-only collectorという仕様なら、その制約をAPI docsへ明記する必要がある。

### Stage 2 判定上の注意

この段階のテストは追加しただけで、GitHub Actionsの完了結果をまだ確認していない。R-04/R-05/R-06のPASSを実行済みとして扱わない。R-05は遅延の観測値、R-04は正常性維持、R-06は現在の更新欠落をそれぞれ区別して評価する。

## 7. 変更範囲監査 (Stage 2)

追加・更新:
- `python/tests/test_review_repro_stage2_20261206.py`
- 本報告書

変更していないもの:
- `src/**`
- `include/**`
- `python/sherpa_embed_asr/**`
- 既存テスト
- `CMakeLists.txt` / GitHub Actions workflow / package metadata
- モデル・fixture・配布物

Stage 2も検証コードと報告書だけを追加し、本体コードの編集は行っていない。

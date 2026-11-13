# リファクタ実施レポート（R0〜R5、ASR 経路 §5、2026-11-09）

[REFACTOR_PLAN.md](REFACTOR_PLAN.md) と [ASR_PATH_PLAN.md](ASR_PATH_PLAN.md) §5 のリファクタをすべて実施し、
**改善・変化なし・悪化（採用せず）** を同じ物差しで測った。

## 計測方法

| 物差し | 内容 |
|---|---|
| ゴールデン | `scripts/golden_events.py`: 11 ケース（JVNV 会議 7・同梱フィクスチャ 4。話者分離あり / なし、llm_context、asr_unit=piece、同期）のイベント列をバイト単位で比較 |
| 会議 DER / RTF | `scripts/refactor_gate.py`: JVNV 会議 6 本（1000 秒）、isolated（ファイルごとにリセット）と continued（flush をはさんで話者を保持）。2 回の平均 |
| CER | ReazonSpeech 200 発話（`eval corpus run`、雑音なし / SNR 10 dB） |
| 競合・メモリ | TSan（6 分の詰めた会話、途中経過・llm_context あり）、ASan + UBSan |
| テスト | `python/tests` 279 件、`benchmark/tests` 134 件、C++ 単体テスト |

機械は 4 コアのクラウド環境（目標機 i5-10310U の約 4.3 倍速）。比較の基準は R0/R1 マージ後の `main`（afa37d0）。

## 総合結果（main → 今回）

| 項目 | main | 今回 | 判定 |
|---|---|---|---|
| e2e RTF（isolated / continued） | 0.0351 / 0.0354 | **0.0254 / 0.0265** | **改善 −28%** |
| 会議 DER_w（isolated / continued） | 0.0954 / 0.0520 | 0.0954 / 0.0520 | 同一 |
| ReazonSpeech CER（雑音なし / SNR 10） | 13.98% / 17.10% | 13.98% / 17.10% | 同一 |
| ゴールデン 11 ケース | — | 全件一致 | 挙動不変 |
| TSan / ASan | 0 / 0 | 0 / 0 | 維持 |
| テスト | 全件成功 | 全件成功 | 維持 |

## リファクタごとの判定

### 改善

| リファクタ | 効果 | 根拠 |
|---|---|---|
| **確定ワーカー複数化（ASR プール、§5）** | e2e RTF **0.0339 → 0.0236（−30%）**、`parallel_workers` 2 / 3 / 4 でほぼ同じ | DER・CER・ゴールデン完全一致。直列（`parallel_workers=1`）とイベント一致（`test_asr_pool`） |
| R0 / R1（前回マージ分） | データ競合 70 → 0、flush 後のキャッシュ誤ヒット 1 → 0、不正オプション値が黙って 0 になる問題、CI 赤 → 緑 | REFACTOR_PLAN「実施結果」 |
| プール統計（`pool_workers`、`pool_wait_sec`） | プールの効き具合が見える（会議 179 秒で順序ワーカーの待ち 0.99 秒 = ASR が先行できている） | `asr_engine_stats_json` |
| push スレッドでのキャッシュ削除の廃止（P3 の修正） | 出力は同一のまま、話者交代探索の窓を再計算しない | ゴールデン一致、決定的（3 回連続一致） |

### 変化なし（保守性のみ。挙動はバイト一致）

| リファクタ | 内容 |
|---|---|
| R2 `StreamState` | ストリーム状態 25 項目を 1 つの値としてリセット（手書きのリセット一覧のずれを解消。書くだけで読まれない 3 カウンタを削除） |
| R2 `EventSink` | コールバック登録・送出ロック・再入検知を 1 クラスに |
| R2 `SplitByPieces` | 区間の文字配分を純粋関数にし、モデル不要の C++ 単体テストを追加 |
| R4 オプション表 | 約 100 分岐の if 連鎖・ダンプ一覧・実行時変更可の一覧を 1 つの表に。`asr_options_dump` 出力がバイト一致 |
| R5 `diarization.cpp` 分割 | 1601 行 → 本体 528・話者交代探索 105・再ラベリング 417・区間ラベル付け 392 |
| ベンチ `--voiceprint` | Python エンジンの強制をやめ、ネイティブ声紋を使う（ヘルプの記述どおりに） |
| CI | nightly に ASan + UBSan ジョブ、smoke に C++ 単体テスト、プロキシ環境向けのオフラインビルド手順 |

### 悪化（採用せず、または既定にしない）

| 試したこと | 結果 | 対応 |
|---|---|---|
| ASR プールの認識器を 1 スレッドにする（Python と同じ） | 途中経過 1 回のデコード中央値 **80 → 97 ms（+21%）**、p90 142 → 180 ms | 既定は 1 のまま（RTF 優先）。途中経過の速さを優先する場合は `asr_pool_threads=0`（RTF 0.0296、途中経過 76 ms） |
| 同上の副作用 | ORT のスレッド数が変わると、まれに僅差の認識結果が入れ替わる（`test_vad_limit` の 1 発話）。CER・DER は同一 | Python 側の比較テストを同じワーカー設定で比べるように修正 |
| 共有トランク経路で、話者交代探索がキャッシュした窓を再利用（P3） | 最初は isolated DER 0.0954 → 0.0815 に見えたが、**スレッドのタイミング依存で出力が毎回変わっていた**。決定的にすると isolated 0.0984・continued 0.0649 と**悪化** | 取り消し |
| int8 デコーダ（`decoder-epoch-99-avg-1.int8.onnx`） | CER **+0.69 / +1.09 ポイント**、RTF 変化なし | 採用せず（既定は float のまま） |
| 話者交代探索を確定ワーカーへ移す（R3） | 切り位置で即座にストリーム位置を動かすため、移すと分割が非同期の進み具合に依存し決定性と同期 / 非同期の一致を失う | 移さない。スレッドごとの担当を `engine.hpp` に明記 |
| リングバッファ・コピー削減（B2 / B3） | perf で onnxruntime 外の CPU 時間は 2% 未満 | 効果が無いので実施せず |
| Python 専用オプション 6 件の削除（D1） | 4 件は schema で評価専用、1 件は評価用、1 件はホスト側の機能 | 意図どおりなので変更なし |

## 補足

- 認識結果の差はすべて「ORT のスレッド数」と「意図した変更（P3、取り消し済み）」で説明がつき、それ以外の出力差は無い。
- 同時期の検討: [NOISE ROBUSTNESS（ASR_PATH_PLAN §1）](ASR_PATH_PLAN.md)、[CONTEXT_CORRECTION.md](CONTEXT_CORRECTION.md)。

---

## 2 巡目（A1〜E2、2026-11-09）

比較の基準は 1 巡目の結果。物差しは同じ（ゴールデン 11 ケース、JVNV 会議 6 本、ReazonSpeech 200 発話、テスト）。

| リファクタ | 判定 | 効果・根拠 |
|---|---|---|
| **B2** 共有トランクの発話端の窓を個別に埋め込む（`share_edge_windows`、既定 有効） | **改善** | 会議 DER_w isolated **0.0954 → 0.0750**（meet05 0.200 → 0.015）、continued 0.0521 → 0.0518。決定的、RTF 変化なし |
| **B1** `asr_pool_threads` の自動設定（途中経過あり = コア数 / 2、なし = コア数 / ワーカー数） | **改善** | 途中経過のデコード中央値 76 ms（プール導入前 80 ms に戻った）、ライブの e2e RTF 0.031（−9%）、ファイル処理 RTF 0.024（−26%）。DER 同一 |
| **A3** システム時刻ベースの一意な時刻（`t0_unix` / `t1_unix`） | 機能追加 | 停止・再開をまたいでも時刻が重ならない。導入時に RELABEL の時刻を session 時刻にしたことで continued DER が 0.052 → 0.134 に**悪化**したため、RELABEL は現在のストリームの時刻に戻した |
| **C1 / C2** LLM 呼び出しの共通化（LlmWorker、Windows + POSIX）、検出しきい値 −1.0 → −0.5 | 改善 | 整形（polish）が Linux でも動く。低確信度の再現率 0.01 → 0.27（JVNV） |
| **A1 / A2** 区切り判定の純粋関数化、engine.cpp の 3 分割、FinalizeQueue の切り出し | 変化なし（保守性） | ゴールデン一致。モデル不要の単体テストを追加 |
| **D1〜D3** オプション表を schema から生成、設定構造体のサイズ照合、C# SafeHandle | 変化なし（保守性） | `asr_options_dump` 一致。生成物が古いとテストが落ちる |
| **E1 / E2** Python 実装の役割の明記、ベンチページの資材をファイル化 | 変化なし（保守性） | — |

マージ前の検証で見つかった不具合: 一意な時刻（A3）の `t0_unix` / `t1_unix` は実行のたびに変わる実時刻なのに、
ネイティブと Python の一致テスト 7 件が比較対象に含めていた → 比較から除外（ネイティブ専用の欄）。

## 3 巡目: LFM2.5 による確定文の文脈補正（2026-11-09）

詳細は [LFM_CORRECTION.md](LFM_CORRECTION.md)。

| 変更 | 判定 | 効果・根拠 |
|---|---|---|
| LFM2.5-230M Q8 の語彙を日本語に絞る（65,536 → 17,022） | **改善** | 247 → 192 MB、候補選択・検出の精度は同一、順伝播 41 → 36 ms |
| llama-server での生成による提案 → プロセス内 llama.cpp での選択式補正（聞き直し + 2 択） | **改善** | CER ReazonSpeech 13.21% → 12.98%、JVNV 13.27% → 13.10%（AMX の修正後）。ASR の RTF は変化なし |
| 音響的な確認（ASR の対数確率）を確定補正の条件に追加 | **改善** | 無しでは ReazonSpeech 3 改善 / 4 悪化、有りで 1 / 0 |
| 読点の LFM 判定（不要な「、」を外す） | **改善** | 読点 F1 JVNV 0.475 → 0.522、ReazonSpeech 0.283 → 0.327 |
| LFM で読点を足す | 悪化 | 片方のデータで調整するともう片方で悪化（0.475 → 0.373）。採用せず |
| INT4 ONNX 化（[LFM_INT4_ONNX_STUDY.md](LFM_INT4_ONNX_STUDY.md)） | 悪化 | 3.6〜4 倍遅く、選択が −7 ポイント。採用せず |
| 聞き直しをエンジンの認識器で兼ねる | 悪化 | メモリ −236 MB だが ASR の RTF +50%、CER 改善なし。採用せず |
| 書き出し（TranscriptNative）の排他 | 不具合予防 | 補正スレッドが書き出しを書き換えるため |
| 初期化警告の順序 | 不具合修正 | `correction_unavailable` が `asr_engine_init_warnings` に出ていなかった |
| 聞き直しを別スレッドで実行（AMX 搭載 CPU） | **不具合修正** | onnxruntime が AMX のタイル設定を書き換え、同じスレッドの LFM のスコアが壊れていた。修正後は再配置なしの結果とほぼ一致 |

検証: ゴールデン 11 ケース一致（補正なし）、C++ 単体テスト・Python 283 件・ベンチ 132 件成功、
TSan（話者分離 + 補正）データ競合 0、ASan + UBSan 検出なし。

---

## 4 巡目: 深掘りしていなかった項目の検証（2026-11-13）

[REFACTOR_PLAN.md](REFACTOR_PLAN.md) などで「候補」「見送り」「未着手」のまま、数字を取っていなかった項目を測り直した。
比較はすべて同じ 4 コアのクラウド環境で、変更前（`de58ab6`）と変更後のビルドを交互に実行した。
ゴールデン 11 ケースは変更後も全件一致。テストは `python/tests` 330 件、`benchmark/tests` 149 件、C++ 単体テストがすべて成功。

### 改善（実装した）

| 項目 | 結果 | 根拠 |
|---|---|---|
| **正文化 OFF のときの文脈補正の聞き直し**（`src/correction.cpp`） | 正文化を切ると、かな漢字表が読み込まれず、会議の語の読みで聞き直しを絞る判定が効かなかった（「表が無いので判断できない」→ 会議の語がある確定をすべて聞き直す）。補正を使う設定では、正文化 OFF でも表を読み込むようにした。会議 181 秒の e2e RTF **0.062〜0.066 → 0.0345**、補正の CPU 8.3〜8.7 → 2.0 秒 | JVNV 150 発話: 補正の CPU RTF **0.0461 → 0.0038**、補正後 CER 11.34 → 11.36%（改善した発話 4 → 3、悪化 0）。ReazonSpeech 100 発話: CPU RTF **0.0205 → 0.0072**、CER 14.36 → 14.40%（改善 1 → 0、悪化 0）。どちらも正文化 ON の既定と同じ結果（同じ絞り込み、[LIGHT_CORRECTION.md](LIGHT_CORRECTION.md) §3 の設計どおりのトレードオフ）。表の分のメモリ約 20 MB は正文化 ON の既定と同じ |
| **配布物のかな漢字表を、エンジンが読む部分だけに**（`scripts/prune_kana_kanji.py`、`kana_kanji_check`） | 10.5 → **7.1 MB**（読み 247,646 → 186,905 行）、tar.gz で −1.0 MB、読み込み 0.17 → 0.15 秒 | エンジンの読み込み結果が完全一致（全読みの候補・単語判定、全表記の読み 344,276 件）。`pack_distro` が刈り込みのあとに `kana_kanji_check` で照合し、違えば失敗する。会議 2 本で正文化ありのイベントも一致（非同期の正文化イベントの順序だけ実行ごとに入れ替わる） |

二進形式への変換（[DOWNSIZING.md](DOWNSIZING.md) §2 の候補）は採用しない。刈り込みで −3.4 MB をとったあとの残りは数 MB で、
読み込み処理を 2 つ持つ（学習・評価のスクリプトは TSV を読む）負担に見合わない。読み込みは既に 0.15 秒。

### 変化なし・退行なし（測って確認した）

| 項目 | 結果 |
|---|---|
| e2e RTF が 11-09 版（`0896ad4`）より遅い？ | 同じデータで交互に 2 回: 11-09 版 isolated / continued 0.030 / 0.032、現行 0.034 / 0.035。差はすべて 11-09 以降に既定 ON になった正文化・文脈補正（`Flush` はエクスポートを完全にするため確定文の補正・正文化を待つ）。両方を切ると 0.028〜0.029 で 11-09 版と同等。ライブ処理ではテキスト段は低優先度のスレッドで並行するので e2e に乗らない |
| 会議 DER が SPEC_REPORT（0.075 / 0.052）と違う | この環境の会議セット（JVNV を huggingface.co の parquet から再取得して作り直したもの）は中身が違う。同じセットで 11-09 版 0.0968 / 0.0693、現行 0.0976 / 0.0685（単体 CAM++）で退行なし |
| 共有トランクの meet00 の DER（PLAN §5-4） | 再現した（単体 CAM++ 0.071、トランク 0.129）。ただし会議全体では一貫しない: ゲートの 6 本は isolated 0.0976 / 0.0963・continued 0.0685 / 0.0820（単体 / トランク）、ja_meet 10 本は isolated 0.157 / 0.168・continued 0.078 / 0.072。RTF は同じ。既定（トランク）は変えない |
| meet02 だけ DER 0.29 | 男性 2 人（M1・M2）を会議後の振り直しが 1 人にまとめる（[DIAR_SAME_GENDER.md](DIAR_SAME_GENDER.md) の同性話者の統合）。話者数（4）を指定して振り直しても 0.294 で直らない。埋め込みの改善（PLAN §5-6 の flush 時 ERes2NetV2）が要る |
| 早期確定・話者交代の確定の切れ目での二重（[DIAR_CHANGE_SPLIT.md](DIAR_CHANGE_SPLIT.md)） | ReazonSpeech 400 発話で確定の切れ目 326 か所中、検出器の判定 4 件、本物の二重は 1 件（「八回六対｜六対三」）。残りは別の語の偶然の一致（「…ました｜そうした」）や話し手の言い直し。VAD の切れ目 231 か所の 3 件も同様。CER への影響は 0.01 ポイント未満で、切り方を変える危険に見合わないので直さない |
| B14: 共有トランク（`campplus_trunk.cpp`）のスレッド安全性 | コード上確定で安全: `Load` のあとは読むだけ（ORT のセッション・既定アロケータ・`OrtEnv`）。fbank は呼び出しごとの局所変数。ORT の `Run` は同じセッションへの並行呼び出しに対応している。TSan（nightly）も検出なし |
| B13: Reset 後のタイムライン | A3（2 巡目）で決着済み: ストリームの時刻は Reset で 0 から、セッションの時刻（`t0_unix`・`session_t0`）は続く。新しい会議は `reset_diarization` |
| 統計の `try_lock` スナップショット（R3 の残り） | 残す。確定ワーカーが `work_mu_` を持っている間は直前の `PublishStats` の値を返す（確定 1 件ごとに更新）。ブロックしないことが目的で、TSan も検出なし。atomic / seqlock にしても利用者に見える違いは無い |
| Phase 番号のコメント（M8） | 残り 7 か所は対応する設計ドキュメント（`docs/PHASE*.md`）と Python 実装への参照として残す |

### 評価データ（プロキシ環境）

`datasets-server.huggingface.co` に届かない環境では、JVNV（`scripts/fetch_jvnv_manifest.py`）と
ReazonSpeech（`eval corpus fetch`）を huggingface.co の parquet から同じ行順で読む（`pyarrow` が必要）。
JVNV は 150 / 160 クリップが対応付き（従来と同じ数）。

### 再現

```bash
python scripts/refactor_gate.py --label new --out .cache/eval_gate/refactor.json          # 会議 DER / e2e RTF
python scripts/eval_engine_correction.py --corpus .cache/eval/jvnv --count 150 --options "seibunka=0"
python scripts/eval_engine_correction.py --corpus .cache/reazon_test --count 100 --options "seibunka=0"
python scripts/prune_kana_kanji.py models/seibunka/kana_kanji.tsv /tmp/kk.tsv
./build/kana_kanji_check models/seibunka/kana_kanji.tsv /tmp/kk.tsv configs/seibunka_keep.tsv
python -m sherpa_embed_asr.eval boundaries                                                 # 切れ目の二重
```

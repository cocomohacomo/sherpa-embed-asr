# onnx-embed-diarization（oed）を ASR に統合する計画

リアルタイムの話者ラベリング（声紋＋ユーザラベル）で、RTF・ASR（CER）・DER・WER（日本語では CER / cpCER）を改善する計画。

> **この文書は調査と推論だけで作った。** コードの変更・新規作成・検証実行はしていない。
> 数値はどれも、両リポジトリにすでにある測定結果（下記の出典）と、そこからの推定。
> 「期待効果」は仮説であり、§6 の検証ゲートを通るまで採用しない。

- ホスト: `sherpa-embed-asr`（本リポ。製品エンジンは C++ `src/`、Python は参照実装として凍結。docs/ENGINE.md）
- 統合するもの: `onnx-embed-diarization`（以下 oed。Python `oed/` と、埋め込み計算に依存しない C++ / C ABI `cpp/`）

---

## 0. 結論（要約）

| # | 施策 | 主に効く指標 | 期待（推定） | 根拠 |
|---|---|---|---|---|
| A | 評価の土台をそろえる（公正な DER、ライブ / 終了時、C++ エンジンで逐次かつ決定的に測る） | 全指標の比較可能性 | – | oed の der_fair とホストの `eval der` / `eval meeting` は採点方法が違い、数値を比べられない |
| B | **埋め込みの前処理を学習時と同じにする**（sherpa-onnx の fbank → 学習時と同じ fbank＋CMN。onnxruntime C API で実行） | DER（取り違え） | 終了時の取り違え −30〜40 %（相対） | oed `results/der_refactor_check3.txt`: 同じ CAM++ zh-cn で取り違え 0.084→0.053 / 0.116→0.075、DER 0.124→0.112 / 0.149→0.112 |
| C | 識別層（oed C++）を `AssignEmbedding` に入れる（声紋で確定した区間を登録 ID に固定し、その区間を再ラベリングで動かさない） | DER（ライブ・終了時）、名前の正しさ | 登録ありで DER −0.05 前後（ライブ） | oed results.md §8.2: 0.437→0.381（ホスト Python、登録 3/4 人）。声紋で確定した名前の誤りは 0.5 % |
| D | **リアルタイムのユーザラベル**（label / reject / unlabel / suggest）を C ABI・C#・ベンチ UI まで通す | ライブで名前を付けられる割合、回を重ねたときの精度、ライブ DER | 1 セッション 3 ラベルで常連の正答率 57→96 %（6 回目）。ResNet34 のとき。CAM++ zh-cn では 37→75 % | oed docs/labeling.md §3（模擬ユーザ、JVNV） |
| E | 共有トランク・埋め込みキャッシュ・話者解析と ASR の並行化 | RTF | 話者分離の計算時間 −35〜50 %、合計の壁時間は話者分離と ASR のうち短い方の分だけ減る | oed `results/trunk_campp.json`（窓埋め込み RTF 0.041→0.027）、本リポ docs/DIAR_EMBEDDING.md（目標機で話者分離が 25.6 s / 108 s） |
| F | ライブの再ラベリングを早める・制約付き consolidate を定期的に回す・フレーム補正の C++ 移植 | ライブ DER、終了時 DER | ライブ DER と終了時 DER の差（0.08〜0.3）を縮める | oed der-refactor.md（ライブ 0.19〜0.43、終了時 0.112）、本リポ PHASE19（自動修正でライブ 0.544→0.241） |
| G | 話者の結果を ASR 側で使う（区間一括デコードは維持、話者交代での確定、識別済み話者ごとの用語辞書、LLM 文脈への話者状態） | CER・cpCER・確定遅延 | CER は悪化させない（±0）。cpCER は DER の改善にほぼ比例して下がる | PHASE17: DER 0.444→0.301 で cpCER 0.667→0.356 |

**優先順位**: A → B → C → E → F → D → G（D は差別化機能なので、C の後すぐに C ABI だけ先に出してもよい）。
B だけでモデルを変えずに DER が最も下がり、C・D・F の前提（校正済み LLR が使える埋め込み）にもなる。

---

## 1. 現状

### 1.1 ホスト（sherpa-embed-asr）

| 項目 | 状態 | 場所 |
|---|---|---|
| 製品エンジン | C++（`Engine::FinalizeAudio` → `OnlineSpeakerClusterer::LabelSegment` → `AssignEmbedding`）。確定ワーカーは 1 本・発話順（`parallel_workers != 1`） | `src/engine.cpp:732`、`src/diarization.cpp:1005,1306` |
| 埋め込み | sherpa-onnx C API の `SpeakerEmbeddingExtractor`（独自の fbank: povey 窓・20〜7600 Hz。CMN はメタデータ次第） | `src/diarization.cpp:185-235,707` |
| 話者分離の流れ | 1.5 s 窓 / 0.75 s hop の窓埋め込み → 変化点 → ピースの埋め込みは窓の平均 → オンライン割り当て → segmentation-3.0（重なり・相槌）→ 端の無音を削る | `Plan` / `ChangePoints` / `ApplySegmentation` / `TrimPieces` |
| 修正 | 30 s ごとの自動修正（`MaybeLiveRelabel`）、終了時の再ラベリング（`Relabel`、5 % 未満の吸収、話者数指定） | PHASE17 / PHASE19 / DIAR_OVERCOUNT |
| 文字起こしとの結合 | 区間を 1 回で認識し、文字の時刻でピースに配る（`asr_unit=segment`）。話者交代での即時確定（`FindTurnCut`） | `src/engine.cpp:776-818`、PHASE16/17 |
| 既定モデル | CAM++ zh-cn（ERes2NetV2 は精度優先の設定。目標機で RTF 1.31 なので既定にしない） | DIAR_EMBEDDING.md |

ホストの数値（採点方法はホストの `eval der` / `eval meeting`。collar・参照の作り方が oed と違う）:

| セット | ライブ | 終了時 |
|---|---|---|
| JVNV 短い会議 10 本（DER / cpCER） | 0.427 / 0.609 | 0.292 / 0.332 |
| JVNV 長い会議 17.6 分（DER） | 0.241 | 0.222 |
| 実音声 7spk（DER、CAM++） | 0.075 | 0.143〜0.162 |
| 目標機 RTF（7spk_s4、108 s、CAM++） | 0.53（うち話者分離 25.6 s ≒ 0.24） | – |
| Reazon CER（話者分離オン、区間一括） | 0.105 | – |

### 1.2 oed

| 項目 | 状態 |
|---|---|
| Python アダプタ | `oed.integrations.sherpa_embed_asr.IdentifyingSpeakerClusterer`（ホストの **Python** `OnlineSpeakerClusterer` のサブクラス）。ホスト側のパッチ 0001（ファクトリと speaker_info、15 行）で差し替え。**製品の C++ 経路には未結線** |
| C++ / C ABI | `liboed`（`store` / `decision` / `labeling` / `c_api`）。`oed_session_observe/label/reject/unlabel/name_cluster/consolidate/suggest/next_revision/save_store`。`oed_config.cluster=0` でクラスタリングはホストに任せられる。Python との一致テストあり |
| 声紋ストア | OEDSTOR2（Python と C++ で共通）。埋め込みだけを保存し、音声は保存しない |
| 測定（ホストの Python に組み込み、公正な DER、collar 0.25、会議 2 本） | 従来 0.125 / 0.159 → フレーム補正 0.124 / 0.149 → **ORT の前処理 0.112 / 0.112**（終了時）。ライブは 0.19〜0.44 で、並列実行のたびに大きくぶれる |
| 未検証 | 日本語の校正（話者が重ならない校正用データがない）、重なりの相手話者の識別（評価会議に重なりがない）、ライブでの効果 |

### 1.3 課題の分析

1. **DER の残りはほぼ取り違え**。公正に採点すると、未検出と誤検出は合わせて約 0.04。取り違えを減らす手段は (a) 埋め込みの質（前処理・モデル）、(b) 制約（声紋・ラベル）、(c) 全体を見た再クラスタリング。
2. **ライブと終了時の差が大きい**（oed: 0.19〜0.44 対 0.112、ホスト短い会議: 0.427 対 0.292）。原因は、序盤のプロトタイプが混ざること、最初の自動修正が 30 s 後で短い会議では効かないこと、そして並列実行で結果がぶれること（Python の区間間並列。C++ の確定ワーカーは発話順なので決定的なはず）。
3. **RTF は話者分離が大きい**。目標機で合計 RTF 0.53 のうち約 0.24 が話者分離。窓埋め込み（変化点検出）が 1 区間につき (長さ−1.5)/0.75+1 回、`FindTurnCut` でも別に埋め込みを計算し、segmentation-3.0 も区間ごとに走る。ERes2NetV2（精度は上）は、このままでは実時間に収まらない。
4. **ASR（CER）は話者分離に引きずられうる**。ピースごとに認識すると CER が悪化していたが、区間一括デコードで解決済み（0.156→0.105）。統合でこの性質を壊さないことが条件（フレーム補正の分割を、認識の単位に持ち込まない）。
5. **WER について**: 日本語の主指標は CER。話者込みの指標は cpCER（ホストの `eval meeting` に実装済み）。英語・中国語のセットがある場合だけ WER / cpWER を併記する。

---

## 2. 目標値（検証ゲートで使う。推定に基づく暫定値）

| 指標 | 現状（ホスト C++、CAM++ zh-cn） | 目標 | 条件 |
|---|---|---|---|
| 終了時 DER（公正な採点） | oed 測定で 0.124 / 0.149 相当 | **≤ 0.11**（登録・ラベルなし） | JVNV 会議 6 本以上 |
| ライブ DER（公正な採点） | 0.19〜0.44 | **≤ 0.20**（登録なし）、**≤ 0.15**（登録 or 3 ラベル） | 同上、C++・逐次・3 回の平均と幅 |
| 長い会議のライブ DER | 0.241 | ≤ 0.18 | JVNV 17.6 分 |
| cpCER（終了時） | 0.332 | ≤ 0.25 | JVNV 短い会議 10 本 |
| CER（Reazon、話者分離オン） | 0.105 | **悪化 ≤ +0.002** | Reazon test |
| 中国語・英語 DER | 0.157 | 悪化なし | 既存 10 本 |
| RTF（目標機、話者分離オン） | 0.53（7spk_s4） | **≤ 0.35**、最終的に README の目標 0.2 に近づける | i5-10310U、CPU |
| 声紋で確定した名前の誤り | 0.5 %（Python 測定） | ≤ 1 % | 登録 3 人＋未登録 1 人 |
| ゲストへの誤名（ラベル運用） | 4.1〜5.6 % | ≤ 5 % | reject 併用 |
| 確定遅延 p90 | 2.18 s（日本語会議） | 悪化 ≤ +0.1 s | |

---

## 3. 統合の形（アーキテクチャ）

### 3.1 取り込み方

- oed の `cpp/` を **CMake のサブプロジェクト**として取り込む（`third_party/oed` に git subtree で固定、または `FetchContent` で特定のコミットに固定）。
  `option(SHERPA_EMBED_ASR_WITH_OED ...)`、既定は OFF から始め、§6 のゲートを通った後に ON にする。
- `liboed` は静的にリンクする（配布物の DLL を増やさない。`scripts/pack_distro*.sh` / `.ps1` は変更不要の見込み）。ライセンスは `benchmark/licenses/` と配布物の NOTICE に追記する。
- Python は参照実装として凍結されているので、**新しい機能は C++ に入れる**（docs/ENGINE.md の段階 3）。oed の Python アダプタとパッチ 0001 は、研究と一致テストの参照として残す。

### 3.2 結線する場所

```
Engine::FinalizeAudio
  └ OnlineSpeakerClusterer::LabelSegment
       ├ Plan()  …窓埋め込み（§5 E で共有トランクに置き換える）
       ├ for piece: AssignEmbedding(emb, t0, t1)
       │     ├ [新] identity_->Observe(emb, t0, t1, overlap) → oed_session_observe（cluster=0）
       │     │       identified → 登録 ID を返す（プロトタイプも同時に更新。Python の _assign と同じ）
       │     │       それ以外   → 従来のオンライン割り当て（link_unverified の扱いも Python と同じ）
       │     └ Record(...)  …履歴に status / assignment / seg_id を追加で持つ
       ├ ApplySegmentation（重なり。[新] 相手話者もまず声紋で照合）
       └ TrimPieces
  └ Retract / EnforceSoftCap / MaybeLiveRelabel（[新] 識別済みの区間は固定。匿名クラスタの昇格）
  └ EmitFinal（[新] speaker_info_json を AsrEvent の末尾に追加）
```

- `DiarizationOptions` に `identity`（ストアのパス・校正 JSON・ポリシー・`link_unverified`・`pin_identified`・`promote_*`）を追加する。
  設定は `python/sherpa_embed_asr/config_schema.json` に `diarization.identity.*` として載せ、Python と C++ で同じ既定値にする（oed の `OED_*` 環境変数は、開発用の上書きとして残す）。
- `oed_session` は `OnlineSpeakerClusterer` が 1 つ持つ。`Reset()` / `ResetDiarization()` で新しいセッションを作り直す（ストアはそのまま）。

### 3.3 ユーザ操作とスレッド

- 確定は確定ワーカー（1 本）で動き、ユーザのラベル操作は UI スレッドから来る。**ロックを ASR の処理中まで持たない**ために、
  ラベル操作は「コマンドのキュー」に積み、確定ワーカーが次の区間の前（または待機中なら即時）に実行する。
  戻り値（変わった区間）は `ASR_EVENT_RELABEL`（`text="label"`）で通知する。同期で結果が必要な呼び出し（`suggest`）は、短いロックで読むだけにする。
- 追加する C ABI（どれも末尾に追加。古い利用側はそのまま動く）:

| 関数 | 内容 |
|---|---|
| `asr_engine_label_segment(engine, t0, t1, speaker_id, display_name, consent_ref)` | 時刻範囲で区間を探して `oed_session_label` |
| `asr_engine_reject_segment` / `asr_engine_unlabel_segment` / `asr_engine_dismiss_segment` | 同上 |
| `asr_engine_suggest_labels(engine, k, buf, len)` | JSON `[{t0,t1,speaker,why,score}]` |
| `asr_engine_save_voiceprints(engine, path)` / `asr_engine_voiceprint_count` ほか | ストア管理（削除・無効化・改名） |
| `AsrEvent.speaker_info_json` | oed の §3 の JSON（`speaker_status` / `assignment` / `confidence` / `reasons` / `candidates`） |

- C#（`csharp/SherpaEmbedAsr`）とベンチアプリ（ブラウザ / ウィンドウ / コンソール）に「この人は〇〇」「この人ではない」「取り消し」「提案を見る」を追加する。
  ベンチの表示は、既存の「再ラベリングに表示が追従する」仕組み（7c81858）をそのまま使う。

### 3.4 書き起こし・書き出し

- `TranscriptNative` は、最新の relabel に加えてラベルによる改訂も反映する（同じ ID の対応付け方法）。
- JSON の書き出しに `speaker_name` / `speaker_status` を足す（SRT / VTT / テキストは名前が確定していれば名前を表示し、そうでなければ従来の `spk_N`）。

---

## 4. 評価の土台（施策 A、最初にやる）

oed の結論とホストの結論を同じ物差しで比べられるようにする。これがないと、以降の施策の採否が決められない。

1. **採点をそろえる**: oed の `scripts/der_fair.py`（参照を発話部分に詰める・collar 0.25・relabel を同じライブ ID で最も重なる行に適用）を、
   ホストの `sherpa_embed_asr.der_eval` / `eval meeting` に `--fair` として入れる（既存の採点も残して両方出す）。
2. **ライブ DER を決定的に測る**: C++ エンジン（`ASR_ENGINE=native`）、確定ワーカー 1 本、同じ入力で 3 回実行し、平均と幅を出す。
   ぶれが 0.01 を超えたら、それ自体を不具合として先に調べる（oed の測定では Python の区間間並列で 0.26〜0.43 ぶれた）。
3. **セット**: JVNV 短い会議 10 本、JVNV 長い会議（14.5 / 17.6 / 18.7 分）、実音声 DER セット（3〜7 人）、中国語・英語 10 本、Reazon test（CER）。
   oed の評価に使った「登録 3 人＋未登録 1 人・登録に使った感情は会議に含めない」条件を `eval meeting --enroll` として再現する。
4. **記録する指標**: DER（ライブ / 終了時、未検出・誤検出・取り違えの内訳）、推定した話者数、CER、cpCER、RTF（合計と話者分離の壁時間。`asr_engine_stats_json`）、確定遅延 p50 / p90、
   名前（声紋で確定: 正 / 誤、クラスタで合流: 正 / 誤）、ゲストへの誤名、RSS。
5. **重なりのある評価データ**: いまはない（oed 施策 8 が未検証）。JVNV のターンを 0.3〜1.0 s 重ねて合成するスクリプト（`make_ja_meeting_jvnv.py` に重なりのオプション）を足す。
6. **日本語の校正用データ**: JVNV の話者は 4 人だけで、評価と重なってしまう。話者が重ならない日本語コーパス（JSUT/JVS の話者、Reazon の話者 ID 付き部分、CV ja）を
   `<話者>/*.wav` に並べ、`scripts/fit_calibration_corpus.py` で校正を学習する。評価セットの話者とは分ける。

---

## 5. 施策の詳細

### B. 埋め込みの前処理を学習時と同じにする（DER）

- **何を**: sherpa-onnx の抽出器は、独自の fbank（20〜7600 Hz）で計算し、メタデータ次第で CMN をする。oed の ORT 実行（学習時と同じ povey / hamming 窓・帯域制限なし・発話ごとの CMN・入力のスケール）に変えたところ、同じ CAM++ zh-cn で取り違えが 3〜4 割減った。
- **C++ での実現方法**（どちらかを選ぶ。推奨は (1)）:
  1. sherpa-onnx が同梱している **onnxruntime の C API を直接呼ぶ**（同じ DLL を使うので、Python の pip 版 onnxruntime の DLL 衝突は起きない）。fbank は C++ で実装する（Kaldi 互換。約 200 行）。
     `oed/features.py` と比べる一致テスト（最大誤差 1e-4）を `asr_parity_tool` に加える。segmentation-3.0 を自前の C++ にしたときと同じ進め方（PHASE14: NumPy 版と最大誤差 6e-5）。
  2. モデルのメタデータ（`feature_normalize_type` など）を直したコピーを配布し、sherpa-onnx の抽出器を使い続ける。実装は小さいが、上限 7600 Hz の差が残る（oed results.md §8.1: EER 5.29 対 4.38）。
- **再調整が必要**: ホストの閾値（`similarity_threshold=0.45` / `change_threshold=0.35` / `relabel_threshold=0.55` / `relabel_micro_threshold=0.7` / `live_center_*`）は、sherpa の前処理の CAM++ に合わせてある。
  oed の `tune_host_thresholds.py` と同じ格子探索を、開発用の会議（評価用とは別）で行う。中国語・英語のセットで悪化しないことも条件にする。
- **期待効果（推定）**: 終了時 DER 0.124 / 0.149 → 0.112 前後（oed の実測がそのまま移ると仮定）。ライブの取り違えも、埋め込みの分離が良くなる分だけ減る見込み（ライブでは未測定）。
- **RTF**: fbank を自前で 1 回計算し、§E の共有トランクと合わせると、窓ごとに fbank を作り直す処理もなくなる。

### C. 識別層の結線（DER・名前）

- `oed_config.cluster=0`（匿名のクラスタリングはホスト）、ポリシーは strict、`link_unverified=true`、`pin_identified=true`（oed の推奨構成）。
- **ストアがない・空のときは、出力がいまとまったく同じ**であることを一致テストにする（oed の `test_no_profiles_is_identical_to_host` の C++ 版）。
- 識別済みの区間は再ラベリング（ライブ・終了時）で改名しない。匿名クラスタ `spk_N` に声が溜まり、声紋で識別できたら `spk_N → 登録 ID` を `ASR_EVENT_RELABEL` で通知する（昇格、4 s / 5 s ごと）。
- **校正**: 英語で学習した校正は日本語で ECE 0.07〜0.14 と大きい。§4-6 の日本語校正ができるまでは strict に固定し、`speaker_status=identified` 以外の名前を UI に「確定」と出さない。
- **期待効果（推定）**: 登録ありで DER −0.05 前後（Python での実測 0.437→0.381 はライブのラベルで採点）。登録なしなら DER は変わらない。

### D. リアルタイムのユーザラベル（差別化機能）

- §3.3 の C ABI・C#・ベンチ UI で、処理中（ファイル・ライブとも）に label / reject / unlabel / suggest / dismiss を使えるようにする。
- ラベルの効果は 3 つ。(1) ラベルした区間とそれ以前の区間をさかのぼって判定し直す（`oed_session_next_revision` → `ASR_EVENT_RELABEL`）、(2) 以降の区間は最初から名前付きで判定する、(3) ストアを保存して次のセッションに持ち越す。
- **ライブ DER への効き方**: oed の測定では、ラベル 4 回で終了時の DER は変わらなかった（終了時の再ラベリングがすでに匿名クラスタを整理しているため）。一方ライブ DER は、ラベルした声が以後混ざらなくなるので下がる余地がある。
  具体的には、ラベル（同じ人の制約）と reject（別の人の制約）を、`MaybeLiveRelabel` のクラスタ統合に **cannot-link / must-link 制約**として渡す（oed の `consolidate` と同じ考え方）。これでライブのプロトタイプが早く正しくなる。
- **UI の方針**（oed labeling.md §3 の結果から）: 区間を確認してもらう形を基本にする。クラスタへの命名は誤りが入りやすい（取り違え 10 %・ゲストへの誤名 29 %）ので補助にとどめる。エンジンの提案（`suggest`）は最初の会議で特に効く。
- **期待効果（推定）**: ホスト既定の CAM++ zh-cn で、常連の正答率は 1 回目 47 % → 6 回目 74〜87 %。B で前処理を直すと ResNet34（ORT）の曲線（57→96 %）に近づく見込み。
- **同意とプライバシー**: 初めて声紋を作るときは `consent_ref` を必須にする。ストアは暗号化できるようにする（oed の `profiles_key_env`）。ゲストの声紋を作らない運用（dismiss / reject だけ）も UI で選べるようにする。

### E. RTF の改善

| 手順 | 内容 | 期待（推定） |
|---|---|---|
| E1 共有トランク | CAM++ を pooling の手前で trunk / head に分ける（oed `trunk.py`）。区間ごとに trunk を 1 回だけ走らせ、窓（1.5 s / 0.75 s）とピースの埋め込みは head（統計 pooling＋射影）だけで計算する | 窓埋め込みの計算 −35 %（oed 実測 0.041→0.027）。窓の EER は悪化しない（5.00→4.27 %）。ピースは窓の平均ではなくフレームのプーリングで作れる |
| E2 埋め込みキャッシュ | `FindTurnCut`（話者交代での確定）と `LabelSegment` が同じ音声の埋め込みを別々に計算している。リングバッファのサンプル位置をキーに trunk の出力を共有する | ターン確定の分を丸ごと削減 |
| E3 話者解析と ASR の並行化 | Python の並列経路と同じように、区間全体の認識を話者解析を待たずに投入する（区間一括デコードでは、認識結果はピースの境界が決まってから配るだけでよい）。C++ の確定ワーカーを「話者解析」と「認識」の 2 本にする | 1 区間の壁時間が「解析＋認識」から「長い方」になる（目標機 4 コア） |
| E4 segmentation-3.0 の間引き | 区間が短い（< 0.5 s）か、窓埋め込みが 1 人で一様（変化点の候補がない）とき、重なり・相槌の判定を省く（設定で選べるようにし、DER の悪化を確かめてから既定を決める） | segmentation 分（RTF 0.031）の一部 |
| E5 INT8 | CAM++ zh-cn の INT8 版を作る（oed `scripts/quantize.py`）。VoxCeleb 版では EER 0.91→0.99、全長 RTF 0.0135→0.0096 | 埋め込み −30 % |
| E6 2 段階埋め込み（ファイル処理） | 処理中は CAM++、終了時の振り直しだけ ERes2NetV2 で長いピースを埋め直す（docs/DIAR_EMBEDDING.md の「次の候補」） | ライブの RTF はそのまま、終了時 DER は ERes2NetV2 並み（7spk 0.162→0.077 の傾向） |

- 識別層（C）の追加コストは、内積と校正だけなので測定誤差の範囲（oed §8.2 で RTF 0.082 対 0.083）。
- RTF は目標機で、「話者分離オン・ライブ（キャプチャあり）」と「ファイル」の 2 通りで測る。CPU の取り合い（docs/CPU_OVERSUBSCRIPTION.md）も確かめる。

### F. ライブ DER を終了時に近づける

1. **最初の自動修正を早める**: `live_relabel_sec` を「最初は 10 s・15 s、以降は 30 s ごと」にする（短い会議では 30 s では最初の修正が間に合わない。PHASE19: 短い会議では 0.444→0.427 の改善にとどまった）。
   ただし、ピース数が少ない段階での修正はラベルを不安定にする（DIAR_OVERCOUNT で吸収を途中の修正から外した理由と同じ）。`live_relabel_min_pieces` と合わせて格子探索する。
2. **制約付きの統合**（oed `consolidate`）: 識別済み区間・ラベル・reject を制約にして、匿名クラスタを校正済み LLR で統合する。30 s ごとの自動修正の後に呼び、プロトタイプの作り直しに反映する。
3. **フレーム補正の C++ 移植**（oed 施策 2・4）: segmentation-3.0 のフレーム（約 17 ms）を、`ApplySegmentation` ですでに計算している。そのフレームで、区間内の 0.3 s 以上の無音を切って発話範囲を詰め、局所話者の切り替わりで分割する（両側 1 s 以上）。
   oed の実測では誤検出 0.027→0.004〜0.008、終了時 DER は 0.125→0.124 / 0.159→0.149。**ライブでの効果は未確認**なので、まずファイル処理だけで既定 ON にし、ライブは §4-2 の決定的な測定で確かめてから決める。
   分割は**話者ラベルと時刻にだけ**使い、認識の単位（区間一括デコード）は変えない（CER を守るため）。
4. **相手話者の識別**（oed 施策 8）: 重なり区間の 2 人目を、まず声紋で照合する。§4-5 の重なりのある評価データができてから採否を決める。

### G. ASR（CER）と話者込み CER（cpCER）

- **守ること**: 区間一括デコード（`asr_unit=segment`）は維持する。B〜F の分割・改名は、文字の配り先と話者 ID を変えるだけで、認識結果そのものは変えない。CER のゲートは Reazon test で +0.002 以内。
- **cpCER**: 話者の取り違えが減ればそのまま下がる。PHASE17 の関係（DER 0.444→0.301 で cpCER 0.667→0.356）から、DER −0.01 あたり cpCER は約 −0.02 と見込む（会議の構成によってかなり変わる）。
- **話者交代での確定**（`FindTurnCut`）: B で前処理を直すと交代の判定も正確になる。E2 のキャッシュで計算も減る。確定遅延 p90 を見る。
- **識別済み話者ごとの用語辞書（新規・opt-in）**: 声紋で確定した話者（`identified`）に、その人がよく使う語（名前・部署・専門用語）の用語辞書（PHASE16 のデコーダバイアス）を、区間単位で切り替えて使う。用語再現率を見る。誤って識別すると逆効果なので、`identified` のときだけにする。**効果は推測で、未測定**。
- **LLM 文脈・整形**: `llm_context` のレコードに `speaker_status` / `speaker_name` を足す（後段の文脈推定で `unidentifiable` を補うため。oed の設計意図）。
- **textless（ASR が空の区間も話者区間として出す）は採用しない**: oed の実測で効果がなかった（未検出が減った分だけ誤検出が増えた）。

---

## 6. 検証ゲート（各段階で、実行してから採否を決める）

| 段階 | 合格条件 | 不合格のとき |
|---|---|---|
| A | 3 回実行したライブ DER の幅 ≤ 0.01（C++・逐次）。oed の der_fair とホストの `--fair` が同じ入力で一致 | 決定的でない原因（スレッド・時刻の丸め）を先に直す |
| B | 公正な終了時 DER −0.01 以上（JVNV 6 本以上の平均）、中国語・英語 DER の悪化なし、fbank の一致テスト（最大誤差 1e-4） | 閾値の再調整をやり直す。だめなら案 (2)（メタデータ修正版）で差を測る |
| C | ストアなしでイベントが従来とバイト単位で一致。登録ありで、声紋で確定した名前の誤り ≤ 1 % | `link_unverified` / ポリシーを見直す |
| D | Python 版 oed と C++ 統合版で、同じ操作列（模擬ユーザ）の結果が一致。UI の操作から 1 区間以内に反映 | コマンドのキューの順序を見直す |
| E | 目標機の RTF −30 % 以上、DER の悪化 ≤ +0.005 | 手順ごとに切り分け、悪化する手順は外す |
| F | ライブ DER −0.03 以上、終了時 DER の悪化なし、短い会議の話者数が過剰にならない | 早めの修正をやめ、consolidate だけ残す |
| G | Reazon CER +0.002 以内、cpCER の改善 | 分割を認識に持ち込んでいないか確認 |

---

## 7. リスクと対策

| リスク | 対策 |
|---|---|
| 前処理を変えると、ホストの既存の閾値・中国語/英語の DER が崩れる | 設定で前処理を選べるようにし（`diarization.embedding_frontend=sherpa|native`）、再調整が済むまでは既定を sherpa のままにする |
| Windows で onnxruntime の DLL を二重に読む | 必ず sherpa-onnx と同じ onnxruntime を使う（C API のヘッダだけ追加し、同じ DLL にリンク）。配布パックの `smoke_engine.py` で確認する |
| 日本語の校正がない（英語の校正は ECE 0.07〜0.14） | strict に固定。§4-6 の話者が重ならない日本語データで校正を作り、ECE ≤ 0.03 を目標にする |
| JVNV は 4 人・演技の感情音声で、合成会議しかない | 実音声 DER セット（3〜7 人）と長い会議を必ず併用する。可能なら社内の実会議（同意あり）を少数用意する |
| ライブで分割・改名が増えると表示がちらつく | 改訂は `final:false` の relabel としてまとめて出し、表示側（ベンチ）は既存の追従方式を使う。改訂の回数を指標に加える |
| ユーザの誤ラベル | 声紋は重心で持つので影響が薄い（ラベルの 10 % が誤りでも取り違え ≤ 2.9 %）。`label_inconsistent` 警告を UI に出す |
| 個人情報（声紋） | 同意の記録を必須にする、暗号化して保存、削除・無効化の API、ゲストの声紋を作らない運用 |
| Python 版と C++ 版のずれ | oed 側の一致テスト（`test_labeling_cpp_parity.py`）と、ホスト側の `asr_parity_tool` に識別の行を足す |

---

## 8. 作業の順序と見積り（目安）

| 順 | 作業 | 主な変更先（予定） | 見積り |
|---|---|---|---|
| 1 | A: 公正な採点・決定的なライブ測定・重なりの合成・`--enroll` | `python/sherpa_embed_asr/der*.py`、`meeting_eval.py`、`scripts/make_ja_meeting_jvnv.py` | 2〜3 日 |
| 2 | oed を CMake サブプロジェクトとして取り込む（OFF） | `CMakeLists.txt`、`third_party/oed` | 0.5 日 |
| 3 | B: fbank＋onnxruntime C API の埋め込み器、一致テスト、閾値の再調整 | `src/diarization.cpp`（`Extractor` の差し替え）、`apps/asr_parity_tool.cpp` | 3〜5 日 |
| 4 | C: `AssignEmbedding` への識別層、`speaker_info_json`、固定と昇格 | `src/diarization.cpp`、`src/engine.cpp`、`asr_c_api.h`、`config_schema.json` | 3 日 |
| 5 | E1〜E3: 共有トランク・キャッシュ・並行化 | `src/diarization.cpp`、`src/engine.cpp` | 4〜6 日 |
| 6 | F: 早めの修正・制約付き統合・フレーム補正の移植 | `src/diarization.cpp` | 3〜4 日 |
| 7 | D: ラベル操作の C ABI・C#・ベンチ UI | `src/c_api.cpp`、`csharp/`、`benchmark/` | 4〜5 日 |
| 8 | G: 話者ごとの用語辞書（opt-in）・LLM 文脈 | `src/engine.cpp`、`src/llm_context.cpp` | 2 日 |
| 9 | 日本語の校正、E5 / E6、目標機での最終測定、配布物 | `configs/calibration/`、`scripts/` | 3〜4 日 |

各段階の後に §6 のゲートで測り、結果を `docs/PHASE20_*.md` に記録する（これまでのフェーズ文書と同じ形）。

---

## 9. 未決事項（判断が必要）

1. oed の取り込み方: git subtree（オフラインでビルドでき、配布も簡単）か FetchContent（更新が楽）か。→ 推奨は subtree。
2. 既定の埋め込みモデル: CAM++ zh-cn のまま前処理だけ直すか、ResNet34 INT8 などに替えるか。→ oed の結果（モデルの差し替えだけでは日本語会議の DER が悪化した）から、まずは**モデルはそのまま、前処理だけ直す**。
3. ユーザラベルの UI をどこまで製品に入れるか（ベンチだけか、C# のサンプルまでか）。
4. 声紋ストアの保存先・暗号鍵の管理（アプリ側の責任か、ライブラリで持つか）。

---

## 出典

- 本リポ: README.md、docs/ENGINE.md、DIAR_EMBEDDING.md、DIAR_OVERCOUNT.md、PHASE14 / 16 / 17 / 19、`src/engine.cpp`、`src/diarization.cpp`、`include/sherpa_embed_asr/{diarization.hpp,asr_c_api.h}`、`python/sherpa_embed_asr/config_schema.json`
- oed: README.md、docs/sherpa-embed-asr-integration.md、docs/der-refactor.md、docs/labeling.md、docs/results.md §8・§9、results/der_refactor_check{,2,3}.txt、results/trunk_campp.json、results/rtf_pipeline_standalone.json、results/host_meeting_jvnv.json、`oed/integrations/sherpa_embed_asr.py`、`oed/trunk.py`、`oed/embedder.py`、`cpp/include/oed/oed_c_api.h`

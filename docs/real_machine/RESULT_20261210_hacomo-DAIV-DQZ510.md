# 実機テスト結果 2026-12-10 hacomo-DAIV-DQZ510

- CPU / コア / RAM / OS: Intel(R) Core(TM) i7-7700 CPU @ 3.60GHz / 4 コア・8 スレッド / 30.3 GB（`free -h` では Mem total 30Gi、available 25Gi）/ Linux hacomo-DAIV-DQZ510 7.0.0-44-generic x86_64（Ubuntu、glibc 2.43）
- 作業ディレクトリ: `/home/hacomo/tmp/sherpa-embed-asr-measure`（このマシンの既存チェックアウト `~/Projects/SPARC` は未変更。Windows の目標機 PC21T0075 は接続されていなかった）
- コミット: `0b1f30869fc7872712bdebd8fb6010e79851a5d9` Merge branch 'cursor/real-machine-report-20261208-pc21t0075-1cc2'（2026-12-09 04:50:24 JST。git の生値は `2026-12-08 19:50:24 +0000`）
- 取得: 2026-12-10 23:14 JST に `origin/main` を clone。その時点で `0b1f308` より新しいコミットは無かった。計測後の 2026-12-10 夜の再 fetch でも `origin/main` は同じ
- Python: `/usr/bin/python3` 3.14.4。venv は同じ 3.14.4（uv）
- sherpa-onnx: pip の 2.0.4。ヘッダはパッケージ内の `include/sherpa-onnx/c-api/c-api.h`。ソースからの再インストールはしていない
- ビルド: システムに gcc / cmake が無いため、`~/.local/toolchain` の cmake 4.5.0 と conda-forge gcc/g++ 16.2.0。Release。リンク時に wheel と toolchain の `lib` を `LIBRARY_PATH` に足した

| 手順 | 結果 | 備考（失敗時はエラーの要点とログのパス） |
|---|---|---|
| 1 資産 | OK（話者埋め込みの trunk は欠ける） | `ASR_FETCH_EMBEDDING=1 bash scripts/fetch_models.sh` と `python3 scripts/fetch_text_assets.py` は完了。diar 実行時に `models/campplus_split/campplus_trunk.onnx` が無く、話者埋め込みは載っていない |
| 2 ビルド・ctest | OK | `unit_tests` Passed 4.17 秒。1/1、exit 0 |
| 4 Python テスト | 未実施 | 今回の依頼は速度・メモリの実測。pytest スイートは回していない |
| 5 ベンチテスト | 未実施 | 手順 6 の 5 ケースだけを単独で実行 |
| 6 実機計測 | 5 ケースとも OK。下表の合格目安はすべて内 | 目標機（i5-10310U）の目安に対する数値。この CPU は目標機より速い。警告に `unknown options ignored` は無い |
| 7 句読点ゲート | 未実施 | コーパスの F1 は測っていない |
| 8 配布 | 未実施 | zip は作っていない |
| 9 UI | 未実施 | 画面の目視はユーザー確認待ち（起動していない） |

## 手順 6 実機計測

音声はモデル同梱 test_wavs 5 本を 3 回つないだ 163.5 秒。ライブラリは `/home/hacomo/tmp/sherpa-embed-asr-measure/build/libsherpa_embed_asr.so` 0.20.0。開始 2026-12-10 23:20:37 JST。計測直前の CPU 空きは約 90%。`audio_speech_dbfs` は全ケース -26.1。`text_degraded` は全ケース 0。

| ケース | 読み込み 秒 | ASR RTF | flush_rtf | 最大メモリ | テキスト CPU RTF | text_latency_max | text_degraded |
|---|---|---|---|---|---|---|---|
| base | 1.50 | 0.033 | 0.035 | 461 MB | 0 | 0 | 0 |
| default | 1.39 | 0.035 | 0.038 | 530 MB | 0.023 | 0.363 s | 0 |
| greedy | 1.47 | 0.025 | 0.028 | 773 MB | 0.019 | 3.387 s | 0 |
| nocorr | 1.35 | 0.030 | 0.031 | 490 MB | 0 | 0.104 s | 0 |
| diar | 1.35 | 0.039 | 0.046 | 625 MB | 0.022 | 1.453 s | 0 |

### init_sec（秒）

| ケース | total | asr | text |
|---|---|---|---|
| base | 1.499 | 1.499 | 0 |
| default | 1.385 | 1.384 | 0.197 |
| greedy | 1.469 | 1.469 | 0.196 |
| nocorr | 1.348 | 1.347 | 0.187 |
| diar | 1.354 | 1.340 | 0.196 |

### 正文化と文脈補正

| ケース | 正文化 | 確定数 | 文脈補正 |
|---|---|---|---|
| base | off（0 件） | 31 | off（確定 0 件、語 0） |
| default | ngram+ranker（31 件） | 31 | ngram（確定 0 件、語 8） |
| greedy | ngram+ranker（32 件） | 32 | ngram（確定 0 件、語 10） |
| nocorr | ngram+ranker（31 件） | 31 | off（確定 0 件、語 0） |
| diar | ngram+ranker（32 件） | 32 | ngram（確定 0 件、語 9） |

default / greedy / nocorr の最初の正文では、「きかせたかった」が「聞かせたかった」になっている。greedy の確定には「ヤンバルクイナとの出会いは40年。」があり、default / nocorr の同じ位置は「今年。」だった。

### 合格の目安（目標機 i5-10310U 向け。このマシンは i7-7700）

| ケース | 目安 | 今回 | 判定 |
|---|---|---|---|
| base | ASR RTF ≤ 0.15 | 0.033 | 内 |
| default | ASR RTF ≤ base の 1.1 倍（0.0363） | 0.035 | 内 |
| default | 正文化の件数 = 確定数 | 31 = 31 | 内 |
| default | 文脈補正が `ngram` | ngram | 内 |
| default | テキスト CPU RTF ≤ 0.1 | 0.023 | 内 |
| default | text_latency_max ≤ 5 秒 | 0.363 秒 | 内 |
| default | 最大メモリ ≤ base + 300 MB（761 MB） | 530 MB | 内 |
| greedy | 報告のみ | ASR RTF 0.025、text_latency_max 3.387 秒 | 報告 |
| nocorr | テキスト CPU RTF ≤ 0.01、待ち ≤ 1 秒 | 0、0.104 秒 | 内 |
| diar | ASR RTF ≤ 0.2 | 0.039 | 内（話者埋め込みは未ロード。下を参照） |

### 2026-12-08 PC21T0075（i5-10310U、コミット e301809、同じ 163.5 秒）との対比

| ケース | PC21 ASR RTF / flush / メモリ / テキスト CPU RTF | 今回 |
|---|---|---|
| base | 0.133 / 0.148 / 413 MB / 0 | 0.033 / 0.035 / 461 MB / 0 |
| default | 0.141 / 0.150 / 490 MB / 0.104 | 0.035 / 0.038 / 530 MB / 0.023 |
| greedy | 0.101 / 0.119 / 679 MB / 0.090 | 0.025 / 0.028 / 773 MB / 0.019 |
| nocorr | 0.126 / 0.134 / 437 MB / 0.002 | 0.030 / 0.031 / 490 MB / 0 |
| diar | 0.169 / 0.193 / 553 MB / 0.099 | 0.039 / 0.046 / 625 MB / 0.022 |

base の ASR RTF は目標機の約 4 分の 1。CPU（1.70 GHz のノートと 3.60 GHz のデスクトップ）と、使った ONNX Runtime（目標機は OpenVINO 同梱の 1.24.1、今回は sherpa-onnx 2.0.4 の wheel）が違う。`0b1f308` は e301809 に Windows 向けの修正を足したマージで、Linux の認識経路のアルゴリズム変更ではない。この差を製品の高速化としては扱わない。

## 気づいた誤り（正文化・句読点）

- default: 「きかせたかった」→「聞かせたかった」（test_wavs を 3 回つないだ音声）
- greedy: 同じ箇所は同じく「聞かせたかった」。別の確定は「ヤンバルクイナとの出会いは40年。」で、default の「今年。」と違う（ビームサーチと greedy の認識差）
- diar: 話者埋め込みが無い状態の先頭は「気象庁は？」で、他ケースの「気象庁は雪や路面の凍結による交通への影響」と区切りが違う

## 失敗の詳細

話者分離の埋め込み本体が無い。

- ケース: diar
- 警告: `trunk_embed_missing: .../models/campplus_split/campplus_trunk.onnx: Load model from .../campplus_trunk.onnx failed. File doesn't exist`
- DER は出ていない（表の DER 列は空）
- ASR 自体は `ok: true`（確定 32 件、ASR RTF 0.039）
- 実行: `PYTHONPATH=python python benchmark/real_machine_check.py --cases base,default,greedy,nocorr,diar --out benchmark_out/real_machine`
- 作業ツリー: `/home/hacomo/tmp/sherpa-embed-asr-measure`、HEAD `0b1f30869fc7872712bdebd8fb6010e79851a5d9`

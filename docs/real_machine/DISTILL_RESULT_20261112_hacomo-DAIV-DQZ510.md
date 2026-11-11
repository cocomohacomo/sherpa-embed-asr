# CAM++ 蒸留 結果（2026-11-12、hacomo-DAIV-DQZ510）

GPU 機 `hacomo-DAIV-DQZ510` で `docs/CURSOR_DISTILL.md`（コミット `bf6143e`）の §0〜§6-1 まで実行した。試運転は既定の学習率と `--lr 1e-4` の 2 回とも step 850 で損失が NaN になった。手順書の表は「`--lr 1e-4` でも nan が続くなら止まって報告」なので、本番（§6-2）・書き出し・学習後の評価（§7）・持ち帰り tar.gz（§8）には進んでいない。学習スクリプトは変更していない。

このファイルが Claude への引き継ぎである。ログ本体はリポジトリに入れていない。GPU 機のログは `runs/logs/6_trial.log`。

## 環境

| 項目 | 値 |
|---|---|
| GPU / VRAM | NVIDIA GeForce GTX 1060 6GB（Pascal, sm_61）。ドライバ 580.178.04。学習中は使用率 100%、メモリ約 5950〜5990MiB / 6144MiB、温度 62〜63C |
| CPU コア / メモリ | 8 スレッド / 30GiB（空きは開始時点で約 24GiB）。Swap 8GiB |
| OS / Python / torch / CUDA | Ubuntu 26.04.1。システムの `python3` は 3.14.4 のため、手順書の 3.10〜3.13 に合わせ uv の CPython 3.12.14 で `.venv` を作った。torch 2.6.0+cu124（`pip install torch --index-url https://download.pytorch.org/whl/cu124`）。`torch.cuda.is_available()` は True。512×512 の matmul は GPU 上で完了した。cu124 ホイールに sm_60 カーネルがあり、sm_61 で動いた |
| ディスク | 終了時点の空き 約 75GB（使用率 83%）。`/` と `/home` は同一ディスク。`/data` は無い |
| コミット | `bf6143e9b94c6cdae367bc6193e2ce6fd368c2f1`（ブランチ `claude/modest-hypatia-939e4o`） |
| 作業場所 | `/home/hacomo/Projects/train-CAM++/sherpa-embed-asr` |

`train.py` は CUDA のとき `torch.autocast(..., dtype=torch.float16)` と `GradScaler` を使う（`amp = dev.type == "cuda"`）。開発機の CPU スモークはこの経路を通らない。

## データ

| | 値 |
|---|---|
| 学習 | ReazonSpeech small（`reazon-research/reazonspeech`、`small`）。ゲート付き。アカウント `hacomo` の既存トークンで読めた。62047 行。壊れた 1 行（index 58004、`00a/cd6fd726264c3.flac`、flac decoder）を除き 62046 ファイル、6.6GB。置き場は `/home/hacomo/Projects/train-CAM++/data/reazon_small` |
| manifest | `python scripts/distill/make_manifest.py` の出力: `train 52405, valid 539, skipped 9102, 96.3 h -> .cache/distill/data`。`train.py` は 3 秒未満（`ctx_sec * 0.75`）を落とすので、ログの学習発話数は 44028。検証は 539 のまま。雑音ファイルは 0（`--noise-dir` なし、合成雑音） |
| 検証 | JVS 100 話者 / 800 発話（`scripts/prepare_jvs_spk.py --max-speakers 100`） |
| 最終評価 | JVNV ok 149 / 160（`scripts/fetch_jvnv_manifest.py`）。学習後の student 評価は未実施 |

## 試運転（6-1）

コマンドは手順書 §6-1。`--steps 2000 --valid-every 500 --save-every 500 --batch 128`、`--workers` は `nproc - 2`（この機は 6）。2 回目は同じコマンドに `--lr 1e-4` を足し、`--out` は同じ `runs/trial`。既定 lr のチェックポイントは上書き前に `runs/trial_nan_lr3e-4/` へ退避した。seed は既定の 0。DataLoader は `shuffle=True`。

速さは約 8.1 秒/step（検証の入った step 550 だけ約 13.2 秒）。GPU 使用率 100% で、特徴量待ちではない。バッチ 128 は 6GB に収まった。`--batch 64` にはしていない。

Procrustes（両方とも、1024 windows）: `cos(student, teacher) 0.005 -> 0.727`。手順書が書く 0.8〜0.9 より低い。スクリプトはここでは止まらない。開発機のスモークは 256 windows で 0.00 → 0.93。

ログの `lr` は `lr_at(step)` で、warmup 1000 ステップの線形増加である。各テンソルの実効学習率はこれに RMS を掛けた値（`train.py` の AdamW グループ）。step 850 はまだ warmup 中で、ピーク学習率には達していない。

既定 `--lr 3e-4` では `lr_at(850) = 2.55e-4`。`--lr 1e-4` では `lr_at(850) = 8.51e-5`。

### 既定 lr 3e-4（2026-11-12 03:21 JST 開始）

ログ先頭: `train 44028 utt, valid 539, noise files 0, sep set 800 clips, device cuda`

| step | sep_1.5s | sep_1s | sep_full | teacher_cos_1.5s | sepfix_1.5s | sepfix_1s |
|---|---|---|---|---|---|---|
| 0 | 0.9958 | 0.9719 | 1.000 | 0.595 | 0.9917 | 0.9490 |
| 500 | 0.9948 | 0.9760 | 1.000 | 0.661 | 0.9896 | 0.9521 |

50 ステップごとの損失（その 50 step の平均）:

| step | lr | ctx | crop | rel | s/step |
|---|---|---|---|---|---|
| 50 | 1.53e-05 | 0.4127 | 0.3796 | 0.01525 | 8.10 |
| 100 | 3.03e-05 | 0.3813 | 0.3587 | 0.01561 | 8.16 |
| 200 | 6.03e-05 | 0.3416 | 0.3365 | 0.01508 | 8.10 |
| 400 | 1.20e-04 | 0.3342 | 0.3304 | 0.01482 | 8.23 |
| 500 | 1.50e-04 | 0.3457 | 0.3398 | 0.01547 | 7.88 |
| 800 | 2.40e-04 | 0.3247 | 0.3222 | 0.01452 | 8.27 |
| 850 | 2.55e-04 | nan | nan | nan | 8.04 |
| 900 | 2.70e-04 | nan | nan | nan | 8.07 |

step 500 で `new best 0.9902`（sep_1.5s は 0.9958 → 0.9948、低下 0.001）。step 800 までは ctx/crop/rel が有限で、ctx は 0.41 から 0.32 台へ下がっている。step 850 で 3 項とも nan。`train.py` は nan では止まらないので step 900 も nan のまま進み、そこでプロセスを止めた（ログは `EXIT:0`）。チェックポイントは `--save-every 500` の step 500。パラメータに NaN は無い。

### やり直し `--lr 1e-4`（2026-11-12 05:37 JST 開始、08:05 JST 頃に検証で停止）

Procrustes と step 0 の valid は 1 回目と同一（cos 0.005 → 0.727、sep_1.5s 0.9958、teacher_cos 0.595）。

| step | sep_1.5s | sep_1s | sep_full | teacher_cos_1.5s | sepfix_1.5s | sepfix_1s |
|---|---|---|---|---|---|---|
| 0 | 0.9958 | 0.9719 | 1.000 | 0.595 | 0.9917 | 0.9490 |
| 500 | 0.9927 | 0.9667 | 1.000 | 0.650 | 0.9844 | 0.9490 |

| step | lr | ctx | crop | rel | s/step |
|---|---|---|---|---|---|
| 50 | 5.10e-06 | 0.4202 | 0.3851 | 0.01522 | 8.14 |
| 100 | 1.01e-05 | 0.4042 | 0.3731 | 0.01554 | 8.14 |
| 200 | 2.01e-05 | 0.3553 | 0.3425 | 0.01527 | 8.10 |
| 400 | 4.01e-05 | 0.3449 | 0.3356 | 0.01502 | 8.21 |
| 500 | 5.01e-05 | 0.3573 | 0.3453 | 0.01563 | 7.86 |
| 800 | 8.01e-05 | 0.3346 | 0.3272 | 0.01474 | 8.26 |
| 850 | 8.51e-05 | nan | nan | nan | 8.07 |
| 900 | 9.01e-05 | nan | nan | nan | 8.08 |
| 950 | 9.51e-05 | nan | nan | nan | 7.97 |
| 1000 | 1.00e-04 | nan | nan | nan | 8.16 |

step 500 までの sep_1.5s の低下は 0.003（手順書の「0.02 以上下がり続ける」には達していない）。teacher_cos_1.5s は 0.595 → 0.650 と上がった。sepfix_1.5s は 0.9917 → 0.9844。`new best` は出ていない。

step 850 で再び 3 項とも nan。その後も学習ループは進み、step 1000 の検証で埋め込みが非有限になり落ちた。

```text
File "scripts/distill/train.py", line 408, in main
    v = validate(...)
File "scripts/distill/train.py", line 243, in validate
    r = ev.evaluate(embed, sep_items, (0.0, 1.5, 1.0), ...)
File "scripts/distill/evaluate.py", line 130, in separability
    z = linkage(pdist(e, "cosine"), "average")
ValueError: The condensed distance matrix must contain only finite values.
```

`best.pt` はできていない。`last.pt` は step 500 の保存で、NaN パラメータは 0。`history.json` は正常終了時にしか書かれないので、この run には無い。

手順書はここで止まる、とある。`--lr 5e-5` は sep が下がり続けるときの項目であり、nan が続いたときは対象外。`--train-bn` は「teacher_cos が 2000 ステップでも step 0 より低い」ときの項目で、2000 ステップまで到達していない。

### Claude が見るべき事実

- NaN の初出は学習率を 3 倍変えても同じ step 850。どちらも warmup の途中（ピーク lr の 85%）で、step 800 の損失は有限。
- 印刷している lr はスケジュール値。重みの更新幅は層ごとの RMS 倍。開発機で問題になった「絶対 lr が小さい層を壊す」経路とは別の設定（相対 lr、BatchNorm 統計は既定で固定）で起きている。
- 損失が nan になっても `train.py` はステップを続行する。検証は `pdist` の非有限値で初めて落ちる。1 回目は step 900 のあと人手で止めたので、この例外は 2 回目だけ。
- Procrustes 後の cos が 0.727 で、手順書と開発機スモーク（0.93）より低い。NaN の前から teacher_cos の検証値は上がっている（0.595 → 0.66 / 0.65）。
- seed 0 で 2 回とも同じ step。同じ順序のバッチに当たっている可能性がある。一方で学習率を変えても step が動かないので、更新幅そのものより、fp16 の順伝播（autocast）か、そのステップのバッチが疑わしい。切り分けはしていない。
- GPU メモリ不足ではない。OOM は出ていない。

## 本番（6-2）

未実行。`runs/d1` は無い。

## 評価（7）

学習前のみ（2026-11-12 00:51〜01:01 JST、CPU onnxruntime、9 分 40 秒）。`runs/eval_before.json`。

| セット | モデル | 全長 oracle / fixed | 1.5s oracle / fixed | 1.0s oracle / fixed |
|---|---|---|---|---|
| jvs | base | 1.000 / 1.000 | 0.996 / 0.992 | 0.972 / 0.949 |
| jvs | teacher | 1.000 / 1.000 | 1.000 / 0.997 | 0.991 / 0.980 |
| jvs | student | | | |
| jvnv | base | 0.974 / 0.917 | 0.875 / 0.818 | 0.826 / 0.771 |
| jvnv | teacher | 0.978 / 0.929 | 0.931 / 0.867 | 0.871 / 0.818 |
| jvnv | student | | | |

埋め込み時間の合計は base 68.6 秒、teacher 463.9 秒。JVNV 1.5s oracle は base 0.875、teacher 0.931。手順書の開発機（0.884 / 0.932）と同じく、先生の方が良い。student は無し。

export.py: 未実施。`runs/trial/best.pt` が無い。確認項目（max|diff|、graph unchanged、sherpa-onnx、trunk parity）はすべて未実施。

## 持ち帰り

tar.gz は作っていない。ONNX は書いていない。アップロードもしていない。`best.pt` / `last.pt` は手順書どおり GPU 機に残している。

| パス | サイズ | 内容 |
|---|---|---|
| `runs/trial/last.pt` | 81MB | `--lr 1e-4` の step 500。NaN なし。best ではない。optimizer と RNG も入っている |
| `runs/trial_nan_lr3e-4/best.pt` | 81MB | 既定 lr の step 500（`new best` の保存） |
| `runs/trial_nan_lr3e-4/last.pt` | 81MB | 既定 lr の step 500 |
| `runs/eval_before.json` | 1.3KB | 学習前の base / teacher |
| `runs/logs/6_trial.log` | | 試運転 2 回のログ |
| `runs/logs/4_reazon.log` `4_manifest.log` `5_before.log` | | データ取得と学習前評価 |
| `models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx` | 27MB | 元の CAM++ |
| `.cache/distill/eres2netv2.onnx` | 69MB | 教師 |

## 気づいたこと

- 最初の取得は、同意前で `Dataset 'reazon-research/reazonspeech' is a gated dataset on the Hub`（403）。同意後、同じアカウントの既存トークンで small が読めた。トークン値はログに出していない。
- 音声デコードに librosa が要ったので `.venv` に入れた（datasets の Audio が要求）。`scripts/distill/` は変えていない。
- 公式の保存ループは壊れた flac 1 行で止まった。その 1 行だけ飛ばして残りを書いた。
- `bzip2` コマンドが無く `tar xjf` が失敗した。落ちていた tar.bz2 は Python の bz2 で展開し、同じ `fetch_models.sh` を再実行した。スクリプトは変えていない。
- システム Python は 3.14 なので venv は 3.12.14。
- ユーザーへの確認は、ゲート付きデータセットの利用条件だけ。同意後に §4 以降を続けた。

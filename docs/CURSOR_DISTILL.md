# CAM++ 蒸留の実行指示（Cursor エージェント用、GPU 機）

この文書は、Cursor のエージェントが GPU 機で上から順に実行するための指示です。
方式・根拠・調整の考え方は [DIAR_DISTILL.md](DIAR_DISTILL.md) にあります。先に読んでください。

目的: 話者分離の声の特徴量モデル CAM++ に、精度の高い ERes2NetV2 の判断を日本語の音声で覚えさせ（蒸留）、
**同じ構造・同じ速さのまま**話者の取り違えを減らす。結果の ONNX をこのリポジトリのエンジンに差し替えて評価するのは、
持ち帰った後に開発機で行う（この作業の範囲外）。

## エージェントへの約束事

- **スクリプトのロジックは直さない**。動かないときは、エラー全文・コマンド・環境を報告に書いて止まる。
  ただし次は許可する: 依存パッケージの版の調整、パスの指定、`train.py` の引数（§6 の調整表の範囲）。
- 各手順の出力は `runs/logs/<手順番号>.log` に保存する（`2>&1 | tee`）。
- 学習は**途中保存から再開できる**。止まったら同じコマンドに `--resume` を付けて再実行する（最初からやり直さない）。
- 大きなファイル（音声、`*.onnx`、`*.pt`）は git に入れない（`.gitignore` 済み）。持ち帰り方は §8。
- 最後に §9 の報告テンプレートを埋めた `docs/real_machine/DISTILL_RESULT_<yyyymmdd>_<PC名>.md` を作り、
  作業ブランチにコミットして push する。main へのマージはユーザーの指示があるときだけ。
- 外部への公開（データやモデルのアップロード、共有リンクの作成）は、**ユーザーに確認してから**行う。
- 判断に迷ったら（データの利用条件、ディスク不足、想定外の数値）、推測で進めずユーザーに聞く。

## 0. 環境の確認

想定: Linux（Windows なら WSL2 の Ubuntu を推奨）、NVIDIA GPU（VRAM 12 GB 以上）、CPU 8 コア以上、空きディスク 200 GB 以上（ReazonSpeech small なら 30 GB 程度）。

```bash
nvidia-smi
nproc
free -g
df -h .
python3 --version            # 3.10〜3.13
```

報告に GPU 名・VRAM・CPU コア数・メモリ・ディスクを書く。

## 1. リポジトリと依存

```bash
git clone https://github.com/cocomohacomo/sherpa-embed-asr.git   # 既にあれば不要
cd sherpa-embed-asr
git fetch origin
git checkout claude/modest-hypatia-939e4o
git pull origin claude/modest-hypatia-939e4o
git log --oneline -3

python3 -m venv .venv && . .venv/bin/activate
pip install -U pip
pip install torch --index-url https://download.pytorch.org/whl/cu124   # nvidia-smi の CUDA 版に合わせる
pip install -r scripts/distill/requirements.txt
pip install huggingface_hub "datasets<4"
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
mkdir -p runs/logs
```

`torch.cuda.is_available()` が `False` なら止まって報告する。

## 2. モデル

```bash
ASR_FETCH_EMBEDDING=1 bash scripts/fetch_models.sh 2>&1 | tee runs/logs/2_models.log   # CAM++ ほか（models/）
mkdir -p .cache/distill
curl -L -o .cache/distill/eres2netv2.onnx \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx
ls -la models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx .cache/distill/eres2netv2.onnx
```

CAM++ は約 28 MB、ERes2NetV2 は約 71 MB。
`fetch_models.sh` が動かない環境では、CAM++ だけ次で取る:
`curl -L -o models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx`

## 3. 評価・検証データ

```bash
python scripts/prepare_jvs_spk.py --max-speakers 100 2>&1 | tee runs/logs/3_jvs.log   # 検証用 → .cache/eval/jvs_spk
python scripts/fetch_jvnv_manifest.py 2>&1 | tee runs/logs/3_jvnv.log      # 最終評価用 → .cache/eval/jvnv
ls .cache/eval/jvs_spk | head; ls .cache/eval/jvs_spk | wc -l
python -c "import json; r=json.load(open('.cache/eval/jvnv/manifest.json')); print(len(r), sum(x.get('ok',True) for x in r))"
```

JVS は 90〜100 話者（JVNV の話者は除外済み）、JVNV は 140 発話以上（`ok` が true のもの）あること。

**JVNV は最終評価専用**。学習の検証やモデル選択には使わない（`--sep-set` には JVS を渡す）。

## 4. 学習データ（ReazonSpeech）

ReazonSpeech は Hugging Face で**利用条件への同意が必要**なデータセット。
エージェントはここで止まり、ユーザーに次を頼む:

1. https://huggingface.co/datasets/reazon-research/reazonspeech で利用条件に同意する
2. この機械で `huggingface-cli login`（または `HF_TOKEN` を設定）する

同意とログインが済んだら、small（約 100 時間）を 16 kHz の WAV で書き出す:

```bash
python - <<'EOF' 2>&1 | tee runs/logs/4_reazon.log
import os, sys
sys.path.insert(0, "python")
from sherpa_embed_asr.audio_io import write_wav
from datasets import load_dataset
out = "/data/reazon_small"          # 置き場所はディスクに合わせて変えてよい
os.makedirs(out, exist_ok=True)
ds = load_dataset("reazon-research/reazonspeech", "small", trust_remote_code=True, split="train")
for i, row in enumerate(ds):
    a = row["audio"]
    assert a["sampling_rate"] == 16000, a["sampling_rate"]
    d = os.path.join(out, f"{i // 10000:03d}")
    os.makedirs(d, exist_ok=True)
    write_wav(os.path.join(d, f"{i:07d}.wav"), a["array"], 16000, exact=True)
    if i % 5000 == 0:
        print(i, flush=True)
print("done", i + 1)
EOF
```

- 読み込みに失敗したら（`trust_remote_code` 非対応・形式の変更など）、エラー全文を報告して止まる。別の取得方法をユーザーと相談する。
- 書き出したら manifest を作る:

```bash
python scripts/distill/make_manifest.py /data/reazon_small --out .cache/distill/data --valid-share 0.01 \
  2>&1 | tee runs/logs/4_manifest.log
wc -l .cache/distill/data/train.jsonl .cache/distill/data/valid.jsonl
```

## 5. 学習前の基準

```bash
python scripts/distill/evaluate.py \
  --set jvs=.cache/eval/jvs_spk --set jvnv=.cache/eval/jvnv/manifest.json \
  --model base=models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx \
  --model teacher=.cache/distill/eres2netv2.onnx \
  --out runs/eval_before.json 2>&1 | tee runs/logs/5_before.log
```

見方: `full: 0.968/0.915  1.5s: 0.884/0.834` = 全長・1.5 秒片それぞれ「会議ごとの最良の閾値 / 全会議で 1 つの閾値」で正しい話者に付いた割合。
開発機での JVNV の値は base 1.5s 0.884、teacher 1.5s 0.932。teacher が base より明らかに良いことを確認する（逆なら止まって報告）。

## 6. 学習

### 6-0. 2 回目の試運転の前に（2026-11-12 の 1 回目の結果を受けて）

1 回目（[real_machine/DISTILL_RESULT_20261112_hacomo-DAIV-DQZ510.md](real_machine/DISTILL_RESULT_20261112_hacomo-DAIV-DQZ510.md)）は、
学習率 3e-4 / 1e-4 のどちらも step 850 で損失が NaN になった。学習率で変わらないので、fp16（autocast）か特定のバッチが原因とみて、`train.py` を直した:

- **fp16 は既定で使わない**（`--amp` で使う）。CAM++ の統計プーリングの平方根が fp16 で負になりうる。GTX 1060（Pascal）は fp16 がむしろ遅い。
- 損失が NaN / inf のバッチは**更新しない**で飛ばす（ログに `non-finite loss` と出る）。20 回続いたら止まる（`--max-bad-steps`）。
- ほぼ無音の窓（RMS 3e-3 以下）は別の位置を取り直す。

`git pull origin claude/modest-hypatia-939e4o` で取り込み、`runs/trial` を別名に退避してから 6-1 をやり直す。
1 回目の速さ（8.1 秒/step、40,000 ステップで約 90 時間）は fp16 が遅かった可能性があるので、2 回目の s/step を報告に書く。
fp32 でも 1 ステップ 4 秒を超えるなら、6-2 は `--steps 15000 --w-crop 0`（先生の順伝播を 1 回に減らす）にする。

### 6-1. 試運転（約 2,000 ステップ）

```bash
python scripts/distill/train.py \
  --train .cache/distill/data/train.jsonl --valid .cache/distill/data/valid.jsonl \
  --sep-set .cache/eval/jvs_spk --out runs/trial --steps 2000 --valid-every 500 --save-every 500 \
  --batch 128 --workers $(( $(nproc) - 2 )) 2>&1 | tee runs/logs/6_trial.log
```

確認すること（報告に書く）:

- 最初に `procrustes on N windows: cos(student, teacher) 0.0x -> 0.7〜0.9` が出る（1 回目は 0.727）。
- `step ... s/step` の速さ。`nvidia-smi` で GPU 使用率を見る。50% 未満なら特徴量作り（CPU）が律速なので `--workers` を増やす。
- `valid` の行: `sep_1.5s`（JVS の 1.5 秒片）が step 0（学習前の CAM++）から**下がり続けていないこと**。
  `teacher_cos_1.5s` は最初の数百ステップで下がることがある（開発機の試運転で 0.47 → 0.31。回転の初期値はきれいな音で合わせたため）。2,000 ステップまでに持ち直して上がっていくこと。

| 試運転の結果 | 次 |
|---|---|
| `sep_1.5s` が上がる、または横ばいで `teacher_cos_1.5s` が上がる | 6-2 へ |
| `sep_1.5s` が 0.02 以上下がり続ける | `--lr 1e-4` で試運転をやり直す。それでも下がるなら `--lr 5e-5`。どれも下がるなら止まって報告 |
| `non-finite loss` が時々出る（続かない） | そのまま続ける。何ステップ目に何回出たかを報告に書く |
| `non-finite loss` が続いて止まる | `--lr 1e-4` でやり直す。それでも止まるなら、止まった step と直前のログを報告して止まる |
| GPU メモリ不足 | `--batch 64` |
| `teacher_cos_1.5s` が 2,000 ステップでも step 0 より低い | `--train-bn` で試運転をやり直して比べる（BatchNorm の統計を学習データに合わせる） |

### 6-2. 本番（40,000 ステップ）

試運転で良かった引数のまま、ステップ数だけ伸ばす（`--out` は新しい場所）:

```bash
python scripts/distill/train.py \
  --train .cache/distill/data/train.jsonl --valid .cache/distill/data/valid.jsonl \
  --sep-set .cache/eval/jvs_spk --out runs/d1 --steps 40000 \
  --batch 128 --workers $(( $(nproc) - 2 )) 2>&1 | tee -a runs/logs/6_d1.log
```

- 止まったら同じコマンドに `--resume` を付けて再開する。
- 2,000 ステップごとの `valid` 行と `new best` を見る。10,000 ステップ以降で `sep_1.5s` が 3 回続けて best を更新しなければ、止めて 7 へ進んでよい（`best.pt` が残る）。
- 6-1 の調整表以外の変更（損失の重みなど）は、1 回目の本番の結果を報告してから、ユーザーと相談して 2 回目として行う。

## 7. 書き出しと評価

```bash
python scripts/distill/export.py runs/d1/best.pt --out models/campplus_ja_distill.onnx \
  --split-dir models/campplus_ja_distill_split 2>&1 | tee runs/logs/7_export.log

python scripts/distill/evaluate.py \
  --set jvs=.cache/eval/jvs_spk --set jvnv=.cache/eval/jvnv/manifest.json \
  --model base=models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx \
  --model teacher=.cache/distill/eres2netv2.onnx \
  --model student=models/campplus_ja_distill.onnx \
  --out runs/eval_after.json 2>&1 | tee runs/logs/7_after.log
```

`export.py` の確認がすべて通ること:
`torch vs onnx max|diff|` が 1e-3 未満、`graph unchanged`、`sherpa-onnx loads it`、`parity ok`（トランク分割）。
1 つでも失敗したら止まって報告する。

## 8. 持ち帰るもの

```bash
mkdir -p runs/artifacts
cp models/campplus_ja_distill.onnx runs/artifacts/
cp -r models/campplus_ja_distill_split runs/artifacts/
cp runs/d1/history.json runs/eval_before.json runs/eval_after.json runs/artifacts/
cp -r runs/logs runs/artifacts/
(cd runs && tar czf distill_artifacts_$(date +%Y%m%d).tar.gz artifacts)
ls -la runs/distill_artifacts_*.tar.gz
```

この tar.gz（数十 MB）の受け渡し方法は**ユーザーに確認する**（例: 非公開の Hugging Face リポジトリ、共有ドライブ）。
エージェントが自分の判断でアップロードしない。`best.pt` / `last.pt` は追加学習用に GPU 機に残す（持ち帰り不要）。

## 9. 報告テンプレート

`docs/real_machine/DISTILL_RESULT_<yyyymmdd>_<PC名>.md` に次を書き、コミットして push する（ログ本体は入れない）。

```markdown
# CAM++ 蒸留 結果（<yyyy-mm-dd>、<PC名>）

## 環境
| 項目 | 値 |
|---|---|
| GPU / VRAM | |
| CPU コア / メモリ | |
| OS / Python / torch / CUDA | |
| コミット | `git rev-parse --short HEAD` |

## データ
| | 値 |
|---|---|
| 学習 | ReazonSpeech small、発話数 / 時間（make_manifest の出力） |
| 検証 | JVS 話者数 / 発話数 |
| 最終評価 | JVNV 発話数 |

## 試運転（6-1）
| step | sep_1.5s | sep_1s | sep_full | teacher_cos_1.5s |
|---|---|---|---|---|
| 0 | | | | |
| 500 | | | | |
| ... | | | | |
速さ: s/step、GPU 使用率 %。引数の変更（あれば）と理由。

## 本番（6-2）
最終 step、best の step、所要時間。valid の推移（2,000 ステップごと、表）。

## 評価（7）
| セット | モデル | 全長 oracle / fixed | 1.5s oracle / fixed | 1.0s oracle / fixed |
|---|---|---|---|---|
| jvs | base | | | |
| jvs | teacher | | | |
| jvs | student | | | |
| jvnv | base | | | |
| jvnv | teacher | | | |
| jvnv | student | | | |

export.py の確認: max|diff| / graph unchanged / sherpa-onnx / trunk parity

## 持ち帰り
tar.gz のファイル名・サイズ・受け渡し方法。

## 気づいたこと
エラー、想定と違った点、ユーザーに確認したこと。
```

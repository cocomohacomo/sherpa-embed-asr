# 話者の声の特徴量（CAM++）を ERes2NetV2 から蒸留する手順（GPU 機で実行）

話者ラベルの取り違えを減らすため、精度の高い ERes2NetV2（目標機で実時間を超える）の判断を、
今の CAM++ と**同じ構造・同じ速さ**のまま CAM++ に覚えさせる。結果の ONNX はそのまま差し替えられる
（エンジンのコード変更なし。sherpa-onnx の経路と共有トランク経路の両方）。

GPU 機での実行指示（Cursor エージェント用）: [CURSOR_DISTILL.md](CURSOR_DISTILL.md)。Colab / Kaggle の無料 GPU で Claude Code に実行させる差分: [COLAB_DISTILL.md](COLAB_DISTILL.md)。
スクリプト: `scripts/distill/`（`train.py`、`evaluate.py`、`export.py`、`make_manifest.py`、`common.py`）。
開発機（CPU）で全工程を小さく通して動作を確かめた（§6）。本番の学習は GPU 機で行う。

**2027-01-01 の更新**: 先生を ReDimNet2-B6（MIT）に替え、先生の答えを先に計算しておく方式（`cache_teacher.py` → `train_cached.py`）で
1回目を学習した。書き出しでは `export.py --centre-on` で平均の声を引く。区切り検出の追加学習は `train_segmentation.py`。
結果はまだ採用に届かない: [real_machine/DISTILL_RESULT_20270101_COLAB.md](real_machine/DISTILL_RESULT_20270101_COLAB.md)。
2 回目（Kaggle）と、声紋登録した会議の確認: [real_machine/DISTILL_RESULT_20270101_KAGGLE.md](real_machine/DISTILL_RESULT_20270101_KAGGLE.md)。
以下は最初の計画（先生は ERes2NetV2）。

## 1. 狙いと根拠

| | CAM++（今） | ERes2NetV2（先生） |
|---|---|---|
| 埋め込みの時間（JVNV 150 発話） | 12.8 秒 | 47.4 秒 |
| 目標機の話者分離 RTF | 0.53 | 1.31 |
| 話者の分けやすさ（JVNV、平均を引いた後、全長 / 1.5 秒片）※ | 0.968 / **0.884** | 0.977 / **0.932** |

※ `evaluate.py`。3〜4 人・16 発話の模擬会議 60 回、会議ごとの最良の閾値で正しい話者に付いた割合。

- 差が大きいのは**短い区間（1.5 秒）**。会議中のラベルはこの長さで決まる（会議中の誤ラベル率 13〜25%）。
- 両方とも中国語で学習したモデル。日本語の音声で蒸留すれば、言語のずれの補正も同時に入る。
- 蒸留は先生の出力を真似るだけなので、**話者ラベルの無い日本語音声**（ReazonSpeech など）を大量に使える。

## 2. 方式

```
 音声（4 秒の窓）──────────────────────────► 先生 ERes2NetV2（固定） ─► t_ctx
   └ その中の 1〜3 秒の片 ─────────────────► 先生 ──────────────────► t_crop
       └ ＋拡張（他の声・残響・雑音・音量）─► 生徒 CAM++ ─► 回転 R ─► s
 損失 = 1−cos(s, t_ctx) ＋ 0.5 (1−cos(s, t_crop)) ＋ 2 MSE(中心化した類似度行列(s), 同(t_ctx))
```

- **長い文脈 → 短い片**: 先生は 4 秒を聞き、生徒は 1〜3 秒の片だけを聞く。短い区間から「長く聞いたときの答え」を出せるようにする（会議中の判断はこの長さ）。
- **拡張は生徒の入力だけ**: 他の発話を 5〜20 dB 下で重ねる（話し声の雑音・重なり）、合成残響（RT60 0.2〜0.8 秒）、雑音（`--noise-dir`、無ければ白色・茶色）、音量。先生はきれいな音を聞くので、生徒は雑音に影響されない特徴量を学ぶ。
- **回転 R**（学習だけで使い、書き出さない）: CAM++ と ERes2NetV2 の埋め込みは別の空間（最初の cos ≒ 0）。直接合わせると生徒は空間全体を回すことから始め、その間に今の性能を壊す。直交行列 R を挟み、最初に Procrustes で合わせておく（開発機で cos 0.00 → 0.93）。回転は cos を変えないので、生徒自身が先生と同じ形の空間を持つ。
- **類似度行列の損失**: エンジンは会議の平均を引いてから比べるので、バッチの平均を引いた後の類似度の形を先生に合わせる。
- **学習率は各テンソルの大きさに比例**: 書き出された ONNX は BatchNorm が畳み込みに畳み込まれていて、層ごとの重みの大きさが約 1000 倍違う（最初の TDNN 層は平均 5e-4）。普通の Adam（lr 1e-4）では最初の 5 ステップで 1.5 秒片の分けやすさが 0.86 → 0.56 に壊れた。lr = `--lr`（3e-4）× テンソルの RMS にした。
- **書き出しは元のグラフへの重みの書き戻し**: 生徒は onnx2torch で ONNX から作った PyTorch モデルで、学習後の重みを出荷中の CAM++ ONNX の同じ初期値に書き戻す。ノード名・入出力・メタデータ・トランクの分割点がそのまま残り、`split_campplus_trunk.py` もエンジンも変更不要。外部リポジトリのモデルコードは使わない。
- 特徴量はエンジンと同じ fbank（`src/campplus_trunk.cpp` と同じ設定の kaldi-native-fbank）。製品の既定（`embed_backend=trunk`）はこの特徴量を使う。sherpa-onnx の経路とは cos 0.99〜0.999 の差がある（既存の差。学習・評価・製品で同じ特徴量を使う）。

## 3. データ

| 用途 | データ | 注意 |
|---|---|---|
| 学習（ラベル不要） | **ReazonSpeech**（テレビ音声、話者が非常に多い）。small（約 100 時間）から始め、効果を見て medium 以上へ | HF の `reazon-research/reazonspeech` は**利用条件への同意が必要**（ゲート付き）。読み込みスクリプト形式なので `datasets<4` と `trust_remote_code=True` で取得し、16 kHz の wav / flac で保存する。`make_manifest.py` は任意のディレクトリを受け付けるので、他の日本語音声（Common Voice ja など）を足してもよい |
| 雑音（任意） | MUSAN の noise など | 無ければ合成雑音 |
| モデル選択（検証） | **JVS**（100 話者、`scripts/prepare_jvs_spk.py` → `.cache/eval/jvs_spk`） | 声紋の日本語校正にも使っている既存の手順。利用条件は既存の使い方と同じ |
| 最終評価（触らない） | JVNV（4 話者、`.cache/eval/jvnv`）、JVNV 会議・実音声 DER セット（エンジン） | 検証に使わない（過学習の確認のため） |

- 学習データに JVS・JVNV の話者を入れない（評価が甘くなる）。
- 話者の数が効く。同じ番組の発話ばかりにならないよう、`make_manifest.py --group-by-dir` で番組・話者ごとに検証側へ分ける。

## 4. GPU 機での手順

```bash
# 0. 準備（このリポジトリを clone 済み、models/ に CAM++ がある状態）
python -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124   # CUDA に合わせる
pip install -r scripts/distill/requirements.txt
mkdir -p .cache/distill
curl -L -o .cache/distill/eres2netv2.onnx \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx
python scripts/prepare_jvs_spk.py --max-speakers 100   # 検証用 JVS → .cache/eval/jvs_spk
python scripts/fetch_jvnv_manifest.py                  # 最終評価用 JVNV（既にあれば不要）

# 1. 学習データ（ReazonSpeech を /data/reazon に wav / flac で置いた後）
python scripts/distill/make_manifest.py /data/reazon --out .cache/distill/data --valid-share 0.01

# 2. 学習前の基準（CAM++ と先生）
python scripts/distill/evaluate.py --set jvs=.cache/eval/jvs_spk --set jvnv=.cache/eval/jvnv/manifest.json \
  --model base=models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx \
  --model teacher=.cache/distill/eres2netv2.onnx --out .cache/distill/eval_before.json

# 3. 学習（途中保存あり。止まったら同じコマンドに --resume）
python scripts/distill/train.py \
  --train .cache/distill/data/train.jsonl --valid .cache/distill/data/valid.jsonl \
  --sep-set .cache/eval/jvs_spk --out runs/d1 --steps 40000 --batch 128 --workers 16 \
  2>&1 | tee runs/d1.log

# 4. 書き出し（ONNX、トランク分割、互換チェック）
python scripts/distill/export.py runs/d1/best.pt --out models/campplus_ja_distill.onnx \
  --split-dir models/campplus_ja_distill_split

# 5. 評価（JVNV は最終評価、ここで初めて見る）
python scripts/distill/evaluate.py --set jvs=.cache/eval/jvs_spk --set jvnv=.cache/eval/jvnv/manifest.json \
  --model base=models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx \
  --model teacher=.cache/distill/eres2netv2.onnx \
  --model student=models/campplus_ja_distill.onnx --out .cache/distill/eval_after.json
```

持ち帰るもの: `models/campplus_ja_distill.onnx`、`models/campplus_ja_distill_split/`（trunk / head）、
`runs/d1.log`、`runs/d1/history.json`、`.cache/distill/eval_before.json` / `eval_after.json`。

### 目安

- 1 ステップ: 先生の順伝播 2 回（4 秒・片）＋生徒の順伝播・逆伝播（バッチ 128）。特徴量は CPU の DataLoader で作るので、**CPU コア数**（`--workers`）が速さを決めやすい。GPU の使用率が低ければ `--workers` を増やす。
- 40,000 ステップ × 128 = 約 510 万の窓。ReazonSpeech small（約 100 時間、約 6 万発話）なら約 80 周、medium（約 1,000 時間）なら約 8 周。最初は small で 10,000 ステップ回し、検証の推移を見てから伸ばす。
- 検証（`--valid-every 2000`）は JVS の模擬会議 60 回 × 3 種類の長さ。1 回数分。

### 調整の候補（効かないときに 1 つずつ）

| 症状 | 試すこと |
|---|---|
| 最初の検証から下がり続ける | `--lr 1e-4`、`5e-5` |
| 先生との cos が上がらない | `--train-bn`（既定は BatchNorm の統計を出荷時のまま固定。拡張した音の統計に引きずられないため） |
| 先生との cos は上がるが分けやすさが上がらない | `--w-rel 4`（形を重視）、`--w-crop 0`（長い文脈だけを目標に） |
| 雑音のある評価だけ悪い | `--noise-dir` に実雑音、`--p-noise 0.6` |
| 全長は良いが短い片が伸びない | `--crop-sec 1.0,1.5`（短い片だけ） |

## 5. 採否の基準（持ち帰った後、開発機で）

1. 分けやすさ（`evaluate.py`）: JVNV・JVS の 1.5 秒片で CAM++ より上（目標は先生との差の半分以上を埋める）。全長で下がらない。
2. エンジン（差し替え: `diarization.embedding_model` ／ `diarization.trunk_model`・`head_model`）:
   - JVNV 会議・2 分の会議 10 本・長い会議 3 本の誤ラベル率（会議中・振り直し後）、話者数（docs/DIAR_OVERCOUNT.md の測定）
   - 実音声 DER セット 5 本（中国語・英語。悪化しないこと）
   - 話者分離 ON の CER（変わらないはず）
3. 埋め込みの空間が変わるので、合わせて見直すもの:
   - 話者分離の閾値（`similarity_threshold`、`change_threshold`、`relabel_center_threshold` など）を新しいモデルで測り直す
   - 声紋の校正（`scripts/fit_ja_calibration.py`）を作り直し、**登録済みの声紋は登録し直し**（古い埋め込みとは比べられない）
   - 埋め込みキャッシュの互換（モデルのハッシュで分ける）
4. 速さ・サイズは構造が同じなので変わらない（`export.py` がノード列の一致を確かめる）。

## 6. 開発機での動作確認（CPU、小さなデータ）

ReazonSpeech の評価用 218 発話で全工程を通した（`.cache/distill/smoke`）。

| 確認 | 結果 |
|---|---|
| ONNX → PyTorch（onnx2torch） | CAM++ 出力の差 4e-6、ERes2NetV2 2.5e-5。勾配が流れる |
| fbank がエンジンと同じ | 製品既定（トランク経路）と同じ設定。sherpa-onnx の経路とは cos 0.988〜0.999（既存の差） |
| Procrustes の回転 | cos(生徒, 先生) 0.00 → 0.93（256 窓） |
| 学習率の問題の発見 | 普通の Adam（lr 1e-4）で 5 ステップ後に 1.5 秒片 0.86 → 0.56。相対学習率で解消（§2） |
| 相対学習率での試運転（30 ステップ、バッチ 16） | 1.5 秒片の分けやすさ 0.872 → 0.859（BatchNorm 学習）／ 0.872 → **0.884**（統計を固定）。崩れない。統計の固定を既定にした |
| 先生との cos（検証の 1.5 秒片） | 最初の数十ステップで 0.47 → 0.31 に下がる（回転の初期値はきれいな音で合わせたため）。GPU 機の試運転で持ち直すかを見る |
| 書き戻し → ONNX | 617 テンソル（affine の無い最後の BatchNorm の統計を含む）。torch と ONNX の差 5e-6、ノード列は同一（3102）、sherpa-onnx が読める、トランク分割の一致 0 |
| エンジンでの差し替え | `trunk_model` / `head_model` を指定して話者分離 ON で起動・処理できる |

開発機（CPU）の速さは 1 ステップ（バッチ 16）数秒で、学習は GPU 機で行う。

# CAM++ 蒸留を Colab / Kaggle の無料枠で Claude Code に実行させる（2026-11-11）

[CURSOR_DISTILL.md](CURSOR_DISTILL.md)（GPU 機・Cursor 向けの実行指示）を、無料のクラウド GPU（T4）で
**Claude Code CLI** に実行させるための差分。方式は [DIAR_DISTILL.md](DIAR_DISTILL.md)。
手順・約束事・報告テンプレートは CURSOR_DISTILL.md のまま使い、**この文書に書いた点だけ置き換える**。
スクリプト（`scripts/distill/`）は変えない。

## 1. 構成

| ファイル | 役割 |
|---|---|
| `colab/campplus_distill.ipynb` | ノートブック。Drive・シークレット・clone・セットアップ・疎通確認、Claude に対話 / 非対話で任せるセル |
| `colab/setup_colab.sh` | Claude Code CLI と依存の導入、永続化（下表）、`CLAUDE.local.md`（この文書を読ませる）。再接続のたびに再実行 |
| `colab/reazon_cache.sh` | ReazonSpeech の flac を Drive に tar で保存 / 復元（毎回ダウンロードし直さない） |

| 置き場所 | 中身 | 理由 |
|---|---|---|
| Drive `campplus-distill/runs` ← `$REPO/runs` | チェックポイント（`last.pt` / `best.pt`）、ログ、評価 JSON、持ち帰り物 | ランタイムが消えても `--resume` で続ける |
| Drive `cache_distill` ← `.cache/distill` | ERes2NetV2、manifest | |
| Drive `cache_eval` ← `.cache/eval` | JVS（検証）、JVNV（最終評価） | |
| Drive `data/reazon_small/*.tar` | 学習音声の控え | 復元は数分、取り直しは数十分 |
| ローカル `$DATA_ROOT/reazon_small`（`/content/data`） | 学習音声の本体 | 読み出しが速い。manifest は絶対パスなので毎回同じ場所に戻す |
| Drive `claude-home` ← `~/.claude` | Claude Code の会話履歴 | 再接続後 `claude --continue` |
| `models/` | CAM++ など | 毎回 §2 で取り直す（数分） |

Drive の無料枠は 15 GB。ReazonSpeech small の flac、チェックポイント、評価セットで収まる見込みだが、
§4 の後に `du -sh $DISTILL_DIR/*` を報告に書く。

## 2. 認証（Colab のシークレット 🔑 / Kaggle の Add-ons → Secrets）

| 名前 | 必須 | 内容 |
|---|---|---|
| `ANTHROPIC_API_KEY` または `CLAUDE_CODE_OAUTH_TOKEN` | どちらか | API キー（従量）、または手元 PC の `claude setup-token` で作るトークン（Pro / Max の枠） |
| `HF_TOKEN` | §4 で必須 | ReazonSpeech はゲート付き。**ユーザー本人が** https://huggingface.co/datasets/reazon-research/reazonspeech で利用条件に同意したアカウントのトークン |
| `GITHUB_TOKEN` | §9 で必要 | 結果報告の push（Contents: write）。`.git/config` には書かず credential helper で渡す |

秘密は VM 上の `~/.distill_env`（mode 600）にだけ書き、Drive には置かない。
Colab は root で動くため `IS_SANDBOX=1` を設定し、`claude --dangerously-skip-permissions` を使えるようにしている
（使い捨て VM のため。ただし Drive がマウントされているので、Drive 上の成果物を消す操作はしない）。

## 3. CURSOR_DISTILL.md からの置き換え（エージェントはここを優先する）

**約束事**: そのまま守る。加えて:
- ログは `runs/logs/`（= Drive）に `tee` する。Colab のセルや画面の出力だけに頼らない。
- 長い処理（§4 の書き出し、§6 の学習）は **tmux の中**で実行する（`tmux new -A -s work`）。Claude のターミナル操作が切れても続く。
- 無料枠は数時間で切れる。切れたら: ノートブックのセル 1〜3 を再実行 → `source ~/.distill_env && cd $REPO` →
  同じ学習コマンドに `--resume`。§9 の報告にどのステップで何回切れたかを書く。

**§0 環境**: 想定（8 コア・200 GB）は満たさない。Colab 無料は T4（15 GB）・2 vCPU・RAM 12.7 GB・ディスク約 100 GB、
Kaggle は T4×2 または P100・4 vCPU・RAM 30 GB。`nvidia-smi`、`nproc`、`free -g`、`df -h $DATA_ROOT` を報告に書く。
VRAM は 12 GB 以上なので続けてよい。

**§1 リポジトリと依存**: venv は作らない。torch は**ランタイム付属の CUDA 版を使い、入れ直さない**。
`setup_colab.sh` が `requirements.txt`（torch 以外）と `huggingface_hub`・`datasets<4` を入れる。
ブランチは `main`（蒸留のスクリプトは main に入っている）。
`torch.cuda.is_available()` が False なら、ランタイムのタイプ（T4 GPU）をユーザーに確認して止まる。

**§2 モデル**: そのまま。`.cache/distill/eres2netv2.onnx` は Drive にあればスキップ。

**§3 評価・検証データ**: そのまま（Drive に残るので 2 回目以降はスキップ）。

**§4 学習データ**: ユーザーへの依頼は「同意済みアカウントの `HF_TOKEN` をシークレットに入れる」に置き換える。
`HF_TOKEN` が無い、または 401/403 なら止まってユーザーに頼む。
書き出し先は `/data/reazon_small` ではなく **`$DATA_ROOT/reazon_small`**。書き出しの後:

```bash
bash colab/reazon_cache.sh save 2>&1 | tee runs/logs/4_cache.log      # Drive に控え
python scripts/distill/make_manifest.py $DATA_ROOT/reazon_small --out .cache/distill/data --valid-share 0.01 \
  2>&1 | tee runs/logs/4_manifest.log
```

次のランタイムでは `setup_colab.sh` が自動で復元する（manifest の作り直しは不要）。
Kaggle では `$DATA_ROOT` が違うので manifest を作り直す。

**§5 基準**: そのまま。

**§6 学習**: CPU が 2〜4 コアなので、特徴量作り（CPU）が律速になる見込み。
- `--workers $(nproc)`（`nproc - 2` だと 0 になる）。`--save-every 250`（切断で失うのを 250 ステップ以内に）。
- 試運転（6-1）の `s/step` から、40,000 ステップの所要時間と必要なセッション数を計算して**本番の前にユーザーに報告し、ステップ数の指示を受ける**
  （例: 3 s/step なら 33 時間 ≒ Colab 無料で 10 セッション前後、Kaggle の週 30 時間をほぼ使い切る）。
- RAM 不足（DataLoader が落ちる）なら `--workers 1`、続くなら `--batch 64`。
- それ以外の調整は 6-1 の表のとおり。

**§7 書き出しと評価**: そのまま。`models/campplus_ja_distill*` は §8 で `runs/artifacts` に写すので Drive に残る。

**§8 持ち帰り**: tar.gz は `runs/`（= ユーザーの Drive）に作る。これは持ち帰り先としてユーザーが選んだ場所とみなす。
**それ以外へのアップロード（Hugging Face、共有リンクなど）はしない。**

**§9 報告**: ファイル名の PC 名は `colab-t4`（Kaggle なら `kaggle-<GPU>`）。環境の表に「切断の回数・合計 GPU 時間」を足す。
作業ブランチ `distill/colab-<yyyymmdd>` を main から切ってコミットし push する（`GITHUB_TOKEN`）。

## 4. 使い方（人）

1. 上の表のシークレットを登録（「ノートブックからのアクセス」をオン）。ReazonSpeech の利用条件に同意しておく。
2. `colab/campplus_distill.ipynb` を Colab で開き（GitHub から開くかアップロード）、ランタイムを **T4 GPU** にする。
3. セル 0〜4 を実行。4 で Claude が GPU とファイルを答えれば準備完了。
4. Claude に任せる:
   - **対話**: セル A のターミナルで `source ~/.distill_env && cd $REPO && tmux new -A -s claude` → `claude`
     （権限確認を省くなら `claude --dangerously-skip-permissions`）。再接続後は `claude --continue`。
   - **非対話**: セル B に指示を書いて実行（例: 「§0〜§5 を進めて、§6-1 の試運転の結果を報告して止まって」）。
5. 切断されたらセル 0〜3 を再実行し、続きを頼む（「`--resume` で学習を再開して」）。

### Kaggle で長い学習を流す（任意）

Kaggle の「Save Version → Save & Run All」はブラウザを閉じても最大 12 時間走る（週 30 時間まで）。
試運転（6-1）までを Colab で済ませ、本番の長い学習だけ Kaggle に回すのが現実的。
前回の `/kaggle/working/campplus-distill/runs/d1` を次の版の入力（Output をデータセットとして追加）から
`runs/d1` に写して `--resume` する。Claude を使わずに走るので、引数は試運転で決めたものを固定する。

## 5. 未確認の点

- 実際の `s/step`（CPU 2 コアでの特徴量作りの速さ）と、無料枠でどこまで回せるか。最初の試運転で測る。
- ReazonSpeech small の flac の大きさと、Drive 15 GB に控えが収まるか。

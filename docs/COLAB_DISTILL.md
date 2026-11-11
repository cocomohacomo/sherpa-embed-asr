# Colab / Kaggle の無料枠で Claude Code に蒸留させる環境（2026-11-11）

無料 GPU（T4）のランタイムに Claude Code CLI を入れ、Claude にリポジトリ・GPU・Drive を操作させて
**正文化（話し言葉 → 書き言葉）を LFM2.5-230M に蒸留**する。

- 教師: Claude（`claude -p`）または GPU 上のオープンモデル（`--teacher hf`、既定 LFM2.5-2.6B）。
- 生徒: [LiquidAI/LFM2.5-230M](https://hf.co/LiquidAI/LFM2.5-230M)。製品と同じ日本語語彙版 Q8_0 GGUF に書き出し、
  `scripts/eval_seibunka.py` で既存の 230m-ja と同じ条件で比べる。
- 背景: [SEIBUNKA.md](SEIBUNKA.md)。230M は少数例だけでは正文化文を生成できない（半数以上が空、書き換え 85 %）。
  ガードを通った教師の出力だけを学習させ、決まった種類の編集だけをする生成器にできるかを確かめる。

## 1. 構成

| ファイル | 役割 |
|---|---|
| `colab/sherpa_distill.ipynb` | Colab / Kaggle のノートブック。Drive・シークレット・clone・セットアップ・疎通確認、ターミナル（対話）/ セルから任せる（非対話）/ 手動実行 |
| `colab/setup_colab.sh` | Claude Code CLI と依存の導入、`~/.claude`・`.cache`・`models/lfm` を Drive に置く。再接続のたびに再実行してよい |
| `distill/CLAUDE.md` | Colab 上の Claude が読む作業手順と禁止事項 |
| `distill/teacher_label.py` | 教師ラベル。20 文ずつ JSON 配列で依頼、ガードで判定、追記式で再開可能 |
| `distill/train_student.py` | 生徒の全パラメータ学習（TRL、損失は出力部分のみ）。Drive にチェックポイント、再実行で再開 |
| `distill/export_gguf.sh` | HF → Q8_0 GGUF → `prune_lfm_vocab.py` で日本語語彙版 |

## 2. 認証（どちらか 1 つを Colab のシークレットに登録）

| シークレット | 作り方 | 費用 |
|---|---|---|
| `ANTHROPIC_API_KEY` | Claude Console で発行 | 従量課金 |
| `CLAUDE_CODE_OAUTH_TOKEN` | 手元 PC で `claude setup-token` | Pro / Max の利用枠 |

任意: `GITHUB_TOKEN`（private clone と push）、`HF_TOKEN`。シークレットは VM 上の `~/.distill_env`（mode 600）にだけ書き、
Drive には置かない。git はトークンを `.git/config` に書かない credential helper で push する。

Colab は root で動くため、`--dangerously-skip-permissions` を使うには `IS_SANDBOX=1` が要る（setup が設定する）。
使い捨て VM なので許容するが、Drive をマウントしている点は意識すること（Claude は Drive 上のファイルも消せる）。

## 3. 使い方

1. ノートブックを Colab で開く（GitHub から開くか、アップロード）。ランタイムを **T4 GPU** にする。
2. セル 0〜4 を順に実行。4 で Claude が GPU 名を答えれば準備完了。
3. どちらかで作業させる。
   - **対話（A）**: `%xterm` のターミナルで `source ~/.distill_env && cd $REPO && tmux new -A -s claude` → `claude`。
     切断後は同じ手順で `claude --continue`（履歴は Drive）。
   - **非対話（B）**: `TASK` に指示を書いて実行。進捗（発言とツール呼び出し）と費用がセルに流れる。
4. 切断されたらセル 0〜3 を再実行して続ける。ラベル・チェックポイント・GGUF は Drive に残る。

Kaggle（週 30 時間の GPU）でも同じノートブックが動く（シークレットは Add-ons → Secrets、保存先は `/kaggle/working`。
`/kaggle/working` はセッションをまたいで残らないので、Output として保存するかデータセット化する）。

## 4. 学習入力

話し言葉の ASR 出力を 1 行 1 文で与える（`.txt` / `.jsonl` / `eval_engine_correction.py` の rows / `decode_corpus` の `*_asr.json`）。
評価に使わないコーパス（例: ReazonSpeech の train 分割の一部）を `eval_context_correction.decode_corpus` で認識させるのが手軽:

```python
import sys; sys.path[:0] = ["python", "scripts"]
from pathlib import Path
from eval_context_correction import decode_corpus
decode_corpus(Path(".cache/reazon_train"), "reazon_train", 5000)   # → .cache/ctxcorr/reazon_train_asr.json
```

評価セット（JVNV、ReazonSpeech test）は必ず `--exclude` で外す。

## 5. 評価

`eval_seibunka.py` は `.cache/ctxcorr/engine_jvnv.json` と `engine_reazon_gate.json`（`eval_engine_correction.py` の出力）を読む。
手元 PC に既にあれば Drive の `sherpa-distill/cache/.cache/ctxcorr/` にコピーすれば Colab でもそのまま使える。

```bash
python scripts/eval_seibunka.py --models 230m-ja,student --prompts narrow \
    --model-path student=models/lfm/LFM2.5-230M-distill-ja-Q8_0.gguf
```

採否の基準は SEIBUNKA.md と同じ: ガード後 CER が入力より下がり、書き換え > 30 % と読みのずれが既存の制約付き正文化（JVNV 10.74 %）より悪くないこと。

## 6. 注意

- 教師に Claude を使う場合、出力を学習に使うことが利用規約に沿うか（競合モデルの開発に当たらないか）を事前に確認する。
  オープンモデル教師（`--teacher hf`）ならこの懸念はない。
- 無料枠の GPU は混雑時に割り当てられないことがある。ラベル付け（claude-cli 教師）は CPU ランタイムでも進められる。
- 実測（採用率・学習時間・CER）はまだない。Colab での初回実行結果をこの文書に追記する。

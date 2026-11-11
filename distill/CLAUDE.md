# 正文化の蒸留（Colab / Kaggle で Claude Code が作業するとき）

全体の説明: docs/COLAB_DISTILL.md。ここは作業手順と守ること。

## 環境
- `source ~/.distill_env` で `$REPO`（このリポジトリ）と `$DISTILL_DIR`（Drive。ランタイムが消えても残る）が入る。
- 成果物はすべて `$DISTILL_DIR` に置く: `labels/`（教師ラベル JSONL）、`student/`（チェックポイント）、`gguf/`、`report.md`。
  `$REPO/.cache` と `$REPO/models/lfm` は Drive へのシンボリックリンク。
- 無料枠は数時間で切れる。長い処理は `tmux` の中で動かし、`2>&1 | tee $DISTILL_DIR/<name>.log` でログを Drive に残す。
  どのスクリプトも再実行すれば続きから始まる（ラベルは追記式、学習は最後のチェックポイントから）。
- GPU は T4（16 GB、bf16 なし）。生徒 230M は fp32 で全パラメータ学習。

## 手順
1. 入力（話し言葉の ASR 出力、1 行 1 文）を用意する。`distill/common.py` の `read_inputs` が読める形式なら何でもよい。
2. `python distill/teacher_label.py --input <入力> --out $DISTILL_DIR/labels/labels.jsonl --teacher claude-cli --limit N`
   まず `--limit 50` で採用率（kept %）を見る。50% を切るなら教師プロンプトか入力を見直す。
3. `python distill/train_student.py --labels $DISTILL_DIR/labels/labels.jsonl --out $DISTILL_DIR/student`
4. `bash distill/export_gguf.sh $DISTILL_DIR/student/final $DISTILL_DIR/gguf` → `cp $DISTILL_DIR/gguf/*-distill-ja-Q8_0.gguf models/lfm/`
5. `python scripts/eval_seibunka.py --models 230m-ja,student --prompts narrow --model-path student=models/lfm/LFM2.5-230M-distill-ja-Q8_0.gguf`
   既存の 230m-ja と CER・書き換え率・読みのずれを比べ、`$DISTILL_DIR/report.md` に表で残す。

## 守ること
- **評価セットを学習に入れない。** JVNV と ReazonSpeech test（`.cache/ctxcorr/engine_*.json`）は評価専用。
  ラベル付けでは必ず `--exclude .cache/ctxcorr/engine_jvnv.json .cache/ctxcorr/engine_reazon_gate.json` を付ける。
- ガード（書き換え > 30 %、読みのずれ > 25 %）で落ちた行を学習に使わない（train_student.py が自動で除く）。ガードを緩めない。
- 教師呼び出しは課金 / 利用枠を使う。1,000 件を超えるラベル付けの前に件数と見込みをユーザに確認する。
- シークレット（`~/.distill_env`）を表示・コミット・Drive に保存しない。
- コミットするのはコードと docs だけ。モデル・データ・ラベルはコミットしない（.gitignore 済み）。

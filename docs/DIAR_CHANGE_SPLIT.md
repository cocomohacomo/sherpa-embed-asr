# 話者分離 ON の二重認識・文字ゼロ区間の点検（区間内の分割は間の中だけで切る）

## 結論
- 話者分離 ON で CER が上がる（ReazonSpeech 13.3 % → 15.0 %）主因は、**VAD 区間の中を話者変化で分割する処理**
  （Phase 11、`diarization.change_detection`）の**切る位置**だった。
- 分割点は「区間内でいちばん静かな 20 ms」に寄せていたため単語の途中に入りやすく、両側を別々に認識すると
  切れた単語を両方が補って書く（「…八回**六対零**」＋「**六対三**点…」）。0.5〜1 秒の短い区間もでき、
  文字ゼロの区間・3 文字以下の断片・文字の出ない話者（存在しない話者）が増える。
- 分割そのものは必要（短い発言が 0.12〜0.4 s の間で交代する会議では、分割を止めると DER 0.069 → 0.177）。
- 製品既定を **「分割点の近く（±0.375 s）に間（0.1 s 以上、p90 より 20 dB 以上静か）があればその中央で切り、
  無ければ切らない」** に変えた（`diarization.change_cut=pause_only`、`change_snap_pause_sec=0.1`、
  `change_snap_db=20`。製品の既定 — `config_schema.json`、docs/CONFIG.md。話者分離の部品を
  直接使う場合も同じ）。従来の位置は `change_cut=quietest`。

## 評価（すべて同じ版・同じデータで比較）

| | 従来（quietest） | 分割 OFF | **既定（pause_only, 20 dB）** |
|---|---|---|---|
| ReazonSpeech 400 発話 CER（話者分離 ON、雑音なし） | 15.03 % | 13.00 % | **12.65 %** |
| 同上 SNR 10 dB | 17.31 % | 16.08 % | **15.72 %** |
| 同上 断片（3 文字以下の確定、雑音なし） | 66 | **44** | 48 |
| 日本語会議 JVNV 10 本 DER 会議中 / 最終修正後 | 0.455 / 0.342 | **0.416 / 0.289** | 0.461 / 0.351 |
| 同 話者別 CER 最終修正後 | 0.491 | **0.401** | 0.510 |
| 同 CER | 14.39 % | 14.42 % | 14.48 % |
| 間の短い日本語会議（交代の間 0.02〜0.1 s）DER 最終修正後 | 0.369 | **0.352** | 0.369 |
| 同 CER | 14.59 % | **14.29 %** | 14.84 % |
| 実音声会議 real_voice_7spk_s4（交代の間 0.12〜0.4 s）DER ※ | **0.069** | 0.177 | **0.069** |
| real_voice の他 4 本 ※ | 3 案とも同じ（0.075〜0.136） | | |

参考: 話者分離 OFF の ReazonSpeech は 13.28 %（SNR 10 dB 15.65 %）。
※ real_voice は中国語・英語の実音声。日本語 ASR の短文フィルタ（`short_text_min_logprob`）が発話を消して
DER が 0.27〜0.56 に見えるため、話者分離の比較は `--set short_text_min_logprob=off` で測った
（フィルタありでも 3 案の大小は同じ。目標機の測定値もこの影響）。

- 既定案は二重認識を無くし（ReazonSpeech で 3 案中最良）、短い交代の会議の分割も保つ。
- 日本語会議の話者分離は従来とほぼ同じで、分割 OFF ほどは良くならない（DER 最終修正後 0.342 → 0.351）。
  間の中で切った短い区間がクラスタを汚すためとみられ、改善の余地として残す。

その他に試したもの:
- `change_cut=pause`（間があれば中央、無ければ従来の位置）: ReazonSpeech 14.97 % — 二重は間の無い切れ目で起きていた。
- 間の条件 30 dB（既定は 20 dB）: ReazonSpeech 12.52 % だが real_voice_7spk_s4 0.129（交代を見落とす）。
- 最小区間 2 秒（`min_piece_sec=2`）: ReazonSpeech 13.56 %、会議 DER 0.356。
- 境界の両側を 1 s の文脈付きで認識し、文字の時刻でどちらか一方に割り当てる: 二重は消えるが、
  文末の文字は時刻が遅れて付くため境界の文字が両側から落ちる（「上がりました」→「上がり」）。採用せず。

## ラベルと内容の一致
- 確定の文字（文字ごとの時刻）を正解の話者区間に当てると、別の話者の区間に入る文字は全体の約 2.7 %。
  中身は確定の先頭・末尾の 1〜2 文字（文字時刻のずれ、正解から除かれた感嘆「おのれ」「ハハッ」）で、
  別の話者の発話が丸ごと混ざった確定は無かった。切り方による差は無い。
- 話者ラベルの誤り（話者別 CER と CER の差）は、同性話者の取り違え（クラスタリング）が大半。

## 文字ゼロ区間の話者登録（対応済み）
雑音区間（VAD が雑音で反応し、認識結果が空か短文フィルタで消える）は確定・話者イベントを出さないが、
話者のラベル付けは認識の前に行う（区間の分割を兼ねる）ため、雑音が新しい話者として登録され、
話者番号の欠番（spk_0, spk_2）・`speaker_count` の水増し・振り直しの履歴への雑音の混入が起きていた。

- 認識の結果が出たあと、その区間が作った話者で、すべての区間の文字が空なら、イベントを出す前に登録を
  取り消す（Python・C++ 共通。話者分離の部品の `retract`）。そのあと誰も使っていない場合だけ取り消し、
  同じ区間で後から作られた話者の番号は 1 つずつ詰める。話者数の上限による統合と会議中の振り直しは
  取り消しのあとに行う（統合されたあとでは元に戻せないため）。
- 文字の出ない話者番号（`eval consistency` / `eval boundaries` の `speakers_without_text`）:
  ReazonSpeech 11 → 0（発行した番号 313 → 298）、日本語会議 1 → 0、間の短い会議 2 → 0。
- ラベルの正しさ（文字単位）: 20 本中 17 本は変化なし。文字ゼロの話者があった 3 本のうち 2 本も変化なし、
  1 本（meet02）は会議中 140 → 69 字、最終修正後 12 → 84 字と動いた（雑音の話者が無くなり、
  その後のクラスタリングの経過が変わった。1 本だけの変化で、方向は一定ではない）。
- ReazonSpeech 400 発話（話者分離 ON）の CER 12.90 → 12.91 %（変化なし）、断片 49 → 46、幻の確定 1 → 0。
- 途中で見つかった Python / C++ の不一致を修正: 短文フィルタの文字数の数え方（Python は「ー」を数えない）。

## 残っている点（未対応）
- **早期確定・話者交代の確定の切れ目での二重**: 2026-11-13 に中身を確かめた。確定の切れ目 326 か所で `boundaries` の判定は 4 件、本物の二重は 1 件（「八回六対｜六対三」）で、残りは別の語の偶然の一致（「…ました｜そうした」）と話し手の言い直し。CER への影響は 0.01 ポイント未満なので、切り方は変えない（[REFACTOR_REPORT.md](REFACTOR_REPORT.md) 4 巡目）。
- 日本語会議セットで分割 OFF に及ばない点（上記）。

## 再現
データの作り方と置き場所（`.cache/eval/`）は docs/EVAL.md。
```
python -m sherpa_embed_asr.eval corpus run --cache .cache/reazon_test --config configs/asr_diarization.json \
    --snr none,10 --set num_threads_asr=1 [--set diarization_change_cut=quietest]
python -m sherpa_embed_asr.eval boundaries [--set diarization_change_cut=quietest]   # 二重・文字ゼロ区間
python scripts/fetch_jvnv_manifest.py --per-speaker 40
python scripts/make_ja_meeting_jvnv.py --files 10
python scripts/make_ja_meeting_jvnv.py --files 10 --gap-min 0.02 --gap-max 0.1 --out-dir .cache/eval/ja_tight
python -m sherpa_embed_asr.eval meeting [--set diarization_change_cut=quietest]
python -m sherpa_embed_asr.eval consistency                                          # ラベルと内容の一致
git clone --depth 1 https://github.com/csukuangfj/sr-data .cache/eval/sr-data   # real_voice: docs/PHASE11
python -m sherpa_embed_asr.eval der --wav real_voice_7spk_s4.wav --rttm real_voice_7spk_s4.rttm \
    --set short_text_min_logprob=off [--set diarization_change_cut=quietest]
```

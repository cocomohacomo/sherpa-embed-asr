# 話者分離 ON の二重認識・文字ゼロ区間の点検（話者変化での区間分割を既定 OFF に）

## 結論
- 話者分離 ON で CER が上がる（ReazonSpeech 13.3 % → 15.0 %）主因は、**VAD 区間の中を話者変化で分割する処理**
  （Phase 11、`diarization.change_detection`）だった。
- 分割点は「区間内でいちばん静かな 20 ms」に寄せるため単語の途中に入りやすく、両側を別々に認識すると
  切れた単語を両方が補って書く（「…八回**六対零**」＋「**六対三**点…」）。0.5〜1 秒の短い区間もでき、
  文字ゼロの区間・3 文字以下の断片・文字の出ない話者（存在しない話者）が増える。
- Phase 16 以降は「話者交代での確定」（0.15 s 以上の間）と早期確定が話者交代で区切るため、
  区間内の分割を止めても話者分離は悪くならず、**評価したすべてのセットで改善**した。
- 製品既定（`configs/asr_diarization.json`、Python `AsrHarnessConfig`、C++ エンジン）を **OFF** にした。
  `diarization.change_detection=true`（C ABI オプション `change_detection=1`）で従来どおり使える。

## 評価（すべて同じ版・同じデータで ON / OFF を比較）

ReazonSpeech テスト分割 400 発話（38.4 分、10 セッション）、話者分離 ON、雑音なし、ASR 1 スレッド:

| | CER | 挿入 / 脱落 | 断片 | 文字ゼロの区間 | 文字の出ない話者 |
|---|---|---|---|---|---|
| 分割 ON（変更前） | 15.03 % | 856 / 257 | 66 | 79 | 28 / 368 |
| **分割 OFF（既定）** | **13.00 %** | 703 / 233 | **44** | 54 | **10 / 297** |
| 参考: 話者分離 OFF | 13.28 % | 459 / 471 | 19 | — | — |

同じ 400 発話、SNR 10 dB（話者分離 ON）: 分割 ON 17.31 %（断片 66、発話外の確定 3）→ **分割 OFF 16.08 %**（断片 41、
発話外の確定 1）。参考: 話者分離 OFF 15.65 %。製品設定そのまま（`parallel_workers=0`）でも同じ値になる。

日本語会議（JVNV 4 話者、10 本、交代の間 0.12〜0.9 s）:

| | DER 会議中 / 最終修正後 | 話者別 CER 会議中 / 最終修正後 | CER | 確定遅延 p90 |
|---|---|---|---|---|
| 分割 ON | 0.455 / 0.342 | 0.727 / 0.491 | 14.39 % | 2.36 s |
| **分割 OFF** | **0.416 / 0.289** | **0.660 / 0.401** | 14.42 % | 2.21 s |

間の無い交代（同じ素材、交代の間 0.02〜0.1 s、10 本）— 分割 OFF の懸念ケース:

| | DER 会議中 / 最終修正後 | 話者別 CER 最終修正後 | CER | 他の話者の文字の混入 |
|---|---|---|---|---|
| 分割 ON | 0.465 / 0.369 | 0.451 | 14.59 % | 2.68 % |
| **分割 OFF** | **0.457 / 0.352** | **0.434** | **14.29 %** | 2.72 % |

その他に試したもの:
- 最小区間 2 秒（`min_piece_sec=2`）: ReazonSpeech 13.56 %、会議 DER 0.356 — OFF に及ばない。
- 境界の両側を 1 s の文脈付きで認識し、文字の時刻でどちらか一方に割り当てる: 二重は消えるが、
  文末の文字は時刻が遅れて付くため境界の文字が両側から落ちる（「上がりました」→「上がり」）。採用せず。

## ラベルと内容の一致
- 確定の文字（文字ごとの時刻）を正解の話者区間に当てると、別の話者の区間に入る文字は全体の約 2.7 %。
  中身は確定の先頭・末尾の 1〜2 文字（文字時刻のずれ、正解から除かれた感嘆「おのれ」「ハハッ」）で、
  別の話者の発話が丸ごと混ざった確定は無かった。分割 ON / OFF で差は無い。
- 話者ラベルの誤り（話者別 CER と CER の差）は、同性話者の取り違え（クラスタリング）が大半。

## 残っている点（未対応）
- **文字ゼロ区間**: 分割 OFF でも雑音区間（VAD が雑音で反応し、認識結果が空か短文フィルタで消える）や
  相槌検出の区間で起きる。確定・話者イベントは出ないのでラベルと内容はずれないが、内部では話者として
  登録されるため、ReazonSpeech では 297 ラベル中 10 の存在しない話者ができ、`speaker_count` と
  話者番号の欠番に表れる（会議セットでは 0〜1）。
- **早期確定・話者交代の確定の切れ目での二重**: 400 発話で数件（「六対零」／「六対三」など）。
  話者分離 OFF でも起きる早期確定の切れ目の問題。
- 実会議（Phase 11 の real_voice）では再測定していない。目標機で `der_eval` / `eval meeting` を
  `--set diarization_change_detection=true/false` で比べて確認すること。

## 再現
```
python -m sherpa_embed_asr.eval corpus run --cache .cache/reazon_test --config configs/asr_diarization.json \
    --snr none --set num_threads_asr=1 --set parallel_workers=1 [--set diarization_change_detection=true]
python scripts/fetch_jvnv_manifest.py --out /tmp/jvnv --per-speaker 40
python scripts/make_ja_meeting_jvnv.py --manifest /tmp/jvnv/manifest.json --out-dir /tmp/ja_meet --files 10
python scripts/make_ja_meeting_jvnv.py --manifest /tmp/jvnv/manifest.json --out-dir /tmp/ja_tight --files 10 \
    --gap-min 0.02 --gap-max 0.1
python -m sherpa_embed_asr.eval meeting --dir /tmp/ja_meet [--set diarization_change_detection=true]
```

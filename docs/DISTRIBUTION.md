# 配布セット（Distribution package）

## 0.20.0 の変更（0.18.0 から。0.19.0 の「LLM を既定で同梱」は取りやめ）

- **認識を速くし、誤りを減らした**（[ASR_SEARCH.md](ASR_SEARCH.md)）: 認識モデルを onnxruntime で直接動かす（`asr_native_decode`、既定 `true`）。
  開発機で全体の処理時間が 3〜4 割、CPU 時間が 3〜5 割減った。候補の選び方を変え（`asr_length_norm`、既定 0）、
  CER は別の発話で 16.81 → 16.15%。`asr_native_decode=0` で元の認識器に戻る
- **ユーザーが直した文が元に戻らない**: 編集の後に届いた正文化が、書き出しの文を上書きしていた。SRT / VTT は 1 つの字幕を 1 行にし、
  VTT の `&` `<` `>` を書き換える
- **複数チャンネルの入力で、壊れた標本（NaN / Inf）が後まで残らない**: 回り込みの除去と音源分離の内部に残り、以後の言葉が抜けていた
- **欠落を補った確定の文字時刻がずれない**: 継ぎ目で重なった文字を、本文からだけ削っていた
- **話者分離**（[DIAR_OVERCOUNT.md](DIAR_OVERCOUNT.md)）: 3 人の会議が 2 人になる・1 人が何人にも割れる問題を減らした。
  オプション `diarization_warmup_similarity`・`diarization_unsettled_similarity`・`diarization_live_raw_join`・
  `diarization_relabel_raw_merge`・`diarization_relabel_new_similarity`・`diarization_relabel_alike_share`・
  `diarization_relabel_alike_similarity` を追加（既定で有効。[CONFIG.md](CONFIG.md)）
- **句読点モデルを配布物に含めた**（`configs/punct_ja_conv.bin`・`punct_ja_gru.bin`、CC BY-SA 4.0。表記は
  `licenses/punct_ja_conv.NOTICE.txt`）。正文化のモデルと IPAdic / Mozc 由来の表は、どの配布物にも入れない（正文化は既定で切。
  クロスビルドの Windows 版だけに入っていたのをやめた）
- **確定の時刻の重なりを直した**: 途中で新しいストリームになると、前の確定と最大 32 ms 重なることがあった
- **メディア機能の無い Windows（N エディション・Server）でも DLL が読み込める**: Media Foundation は M4A / AAC / WMA を
  読むときだけ使い、無ければそのファイルだけが `ASR_ERR_UNSUPPORTED` になる
- **Windows で日本語名のフォルダに置いても動く**: sherpa-onnx 1.13.3 以前はパスを ANSI で開くため、短い名前（8.3）の無いドライブでは
  「Failed to create Silero VAD」で起動しなかった。コードページのパスを渡す（1.13.4 以降は UTF-8 で開くので、UTF-8 のまま）。同梱ツールの引数も UTF-8 で読む
- **System32 の古い `onnxruntime.dll` で落ちない**: `bin\` を PATH に足しただけのホストは Windows 付属の 1.17 を読み込み、
  作成時に異常終了していた。ライブラリの隣の DLL を先に読み込む。ホストが先に古い版を読み込んでいるときは、エラーで理由を返す
  （どちらも MSVC でのビルド。クロスビルドは起動せずエラーになるだけなので、DLL は exe と同じフォルダに置く）
- **日本語を表示できないコンソールやログでも bench 版が起動する**: 起動の表示で終了していた
- **gcc の入った PC でも bench 版を作れる**: 同梱する numpy のビルドに MinGW が選ばれ、動かない numpy になっていた。Visual C++ に固定
- `scripts\windows\fetch_models.ps1` のあと、作業フォルダが `models\` のままになっていたのを直した
- **エンジン内の LLM を完全にやめた**。外部 LLM との受け渡しは **LLM-Context だけ**（[LLM_INTERFACE.md](LLM_INTERFACE.md)）。
  文脈補正・正文化の採点は文字 n-gram だけ（[LIGHT_CORRECTION.md](LIGHT_CORRECTION.md)）。llama.cpp / ggml / GGUF / libgomp は
  ビルドにも配布物にも入らない（`SHERPA_EMBED_ASR_WITH_LLAMA`、`--with-llm` / `-WithLlm`、`build_llama_sdk.ps1`、
  `fetch_text_assets.py --only llm|lfm` は削除）
  - `correction_lm=llm|lfm`・`correction_model` は互換のため受け付け、n-gram で動かして `correction_llm_retired` を警告する。
    `polish_level≠off` は何もせず `polish_retired` を警告する（`asr_polish_available` は常に 0、`ASR_EVENT_POLISHED` の番号は予約のまま）
  - `seibunka_lm=`（空。以前は LFM2.5 の意味）は `configs/seibunka_ngram.bin` になる
  - 状態の `correction_scorer` / `seibunka_scorer` は `"ngram"` / `"ngram+ranker"` だけ
- **確定の認識はビームサーチが既定**（`asr_beam_search`、既定 `true`）。会議中に足した語（ライブ用語・確定の編集から学んだ語）が、
  認識器を作り直す待ち（目標機で数秒）なしに次の確定から効く。補正の聞き直しも同じ認識器を使い、別の認識器（約 250 MB）を作らない。
  `asr_beam_search=0` で従来の greedy（語が来たら裏でビームの認識器を作る）。開発機での比較（ビーム / greedy）:
  - 速さ: ASR の RTF が 1.3〜2 倍（2 コアの実機相当 0.026 → 0.035、欠落ベンチ 0.039 → 0.065）。文脈補正の CPU も 0.005 → 0.014
  - メモリ: 最大 774 → 532 MB（聞き直し用の 2 つ目の認識器が要らない）
  - 精度: 欠落（音があるのに文字が無い）は 5 データ組すべてで減る（強い雑音 6.42 → 5.29%、残響 0.97 → 0.52% など）が、挿入が増え、
    CER は組により ±1 ポイント（ReazonSpeech 13.91 → 13.69%・SNR 10 dB 17.05 → 16.47%、JVNV 補正後 12.29 → 12.04% は改善。
    放送音声 21.6 → 22.6%、雑踏 12.8 → 13.5% は悪化）
- **greedy の欠落対策**（[COVERAGE.md](COVERAGE.md) §12）: `asr_blank_penalty`（既定 0.3、greedy の認識器にだけ効く）で文字を出しやすくし、
  増えたフィラー・感動詞・笑い声は正文化（`seibunka_fillers`）が節単位で落とす。greedy の正文の CER 13.88 → 12.95%、欠落 2.21 → 2.00%
  （5 組の全体）。ビームの正文も節単位の除去で 14.11 → 13.21%。生の確定（`raw_text`）は変わらない
- **OpenVINO を製品の経路から外した**: `provider` は `cpu` だけ（`openvino:<cfg>` などは初期化が失敗する。`AsrConfig` の欄は構造体の並びを保つため残す）。
  OpenVINO の DLL・設定は配布物に入らない。コードからも取り除いた（Python の `openvino_win` / `sherpa_openvino`、OpenVINO 用の
  Windows スクリプト、`configs/openvino-*.config`、ベンチアプリの GPU/AUTO 選択と OpenVINO の環境表示）
- **LLM の残りも取り除いた**: エンジン内の LLM 用オプション（`polish_residency`・`polish_idle_unload_sec`・`correction_repack`・
  `correction_candidates`・`correction_comma_delta`・`correction_lm_surprisal`）は欄を削除し、古い設定・設定パックにあっても
  黙って受け付ける（未知扱いにしない）。`asr_polish_*` は ABI のため残し、常に失敗。C# の `Polished` / `PolishAvailable` /
  `RequestPolish` は `[Obsolete]`。Python の `seibunka.py` は規則だけになり（LLM の試作と外部の読み辞書の使用を削除）、
  LLM を使う評価スクリプト（`eval_lfm_*`・`eval_seibunka*`・`eval_choice_correction` など 13 本）と `polish` extra を削除
- **LLM-Context の取りこぼしを直した**（[LLM_INTERFACE.md](LLM_INTERFACE.md)）: 正文化・補正の `llm_update` は確定の `id` を
  処理と一緒に運ぶ（以前は `t0_unix` で探し直していたので、テキスト処理の途中で新しい会議にすると最後の確定の更新が落ちた）。
  `normalized` の `edits` は常にオブジェクト、`correction` の `prob` はホストのロケール（小数点が `,`）でも JSON の数。
  話者の振り直しの照合は二分探索（確定 4096 件 × 区間すべての総当たりだった）
- **モデルの換装**（[MODELS.md](MODELS.md)）: ASR モデルの扱い（ファイルの探し方・認識器の作り方・1 回のデコード）を
  `src/asr_model.{hpp,cpp}` にまとめた（主モデル・聞き直し・ほかの言語で 3 重・2 重だったコードが 1 つに）。指定の名前が無ければ
  フォルダの `encoder*` / `decoder*` / `joiner*`（int8 優先）を使うので、別の sherpa-onnx Zipformer は `model_dir` を変えるだけで動く
  （C++ と Python で同じ規則。足りないファイルはエラーに名前が出る）
- **ロケールに依存しない数値**: JSON の数値と、設定・TSV・用語の数値の読み取りを `std::to_chars` / `std::from_chars` に統一
  （`src/text_format.hpp`）。以前はホストが小数点 `,` のロケールにすると、イベントの JSON が壊れ、スキーマの既定値（`0.3` など）が
  0 に読まれた（26 か所の `snprintf("%f")`、9 か所の `atof` / `strtod`）。JSON の文字列エスケープも 11 個の複製を 1 つにし、
  制御文字を落とす実装（話者名・同音異義の JSON）もなくした
- **TextCore（`asr_text_*`）**: オプションをエンジンと同じ解析・既定値で読む（以前は独自の解析で、空白を含む指定が効かなかった）。
  正文化・同音異義のパラメータはエンジンと同じ関数で作る（`src/text_params.hpp`）
- **ライブラリの大きさ**（Linux）: 外に出す記号を C ABI（`asr_*` の 88 個）だけにし（Windows の DLL と同じ。
  `cmake/sherpa_embed_asr.map`）、使わない節を落とし、配布物は記号表を外す（`cmake --install --strip`）。
  `libsherpa_embed_asr.so` 2.86 → 2.22 MB、動的再配置 2233 → 1334 件（読み込みが速い）。C++ の内部を呼ぶ開発用ツール
  （`asr_parity_tool` など）はエンジンのオブジェクトを直接リンクする
- **設定パック SEASET01**（`asr_engine_export_settings` / `asr_engine_import_settings`、[SETTINGS_PACK.md](SETTINGS_PACK.md)）:
  辞書・ライブ用語・同音異義の選択・話者名・声紋・実行時オプションを 1 ファイルで保存・読み戻す
- **音声ファイルの読み込みを C++ ライブラリへ**（`asr_audio_decode_file` / `asr_audio_decode_memory`、[LIBRARY.md](LIBRARY.md)）:
  WAV / W64 / RF64 / AIFF・FLAC・MP3・Ogg Vorbis・CAF（PCM）を dr_libs / stb_vorbis（パブリックドメイン / MIT-0、
  `third_party/audio_decoders`）で、M4A / MP4 / AAC / WMA を Windows の Media Foundation で読む。ベンチ版から
  soundfile（libsndfile）と PyAV（FFmpeg）を外し、LGPL の部品は無くなった。PCM・FLAC は従来と 1 サンプルも違わず
  （102 ファイルで確認）、MP3 / Vorbis は別のデコーダで SNR 70〜140 dB。M4A は Windows 以外では PATH の `ffmpeg`
  （利用者が入れたもの）を使う。Ogg Opus は ffmpeg があるときだけ
- **ライブラリとして配布できる形に**（[LIBRARY.md](LIBRARY.md)）: MIT（`LICENSE`）と同梱部品の表記
  （`licenses/THIRD_PARTY_NOTICES.md`、onnxruntime・sherpa-onnx を追加）。インストールするヘッダーは `asr_c_api.h` だけ
  （内部の C++ ヘッダーは記号を出しておらずリンクできなかった）。エラーコード `AsrErrorCode`
  （`asr_engine_last_error_code` / `asr_error_name`）、大きさ付きの構造体の呼び出し（`ASR_CONFIG_INIT` /
  `ASR_ENGINE_CREATE`）、版のマクロ、`ASR_EVENT_HAS`。ライブラリは `OED_PROFILES` / `OED_CALIBRATION` を読まない。
  pip の名前は `sherpa_embed_asr`、C# は NuGet パッケージ `SherpaEmbedAsr`（MIT）
- **保存の一本化と書き起こし途中データ**（[STORAGE.md](STORAGE.md)）: 設定パック・保存セッション・声紋 DB が同じ容器・暗号化
  （AES-256-GCM、DPAPI / 端末鍵 / パスフレーズ）・書き込み（本人だけ、一時ファイル→置き換え）を使う。
  保存セッション `SEASES01`（`asr_engine_export_session` / `import_session`）で書き起こし・話者の声の特徴・音声（`session_audio`）・
  テキスト設定を保存し、別の PC でも続きから書き起こせる。保存先はオプション `user_dir` で任意に指定でき、相対パスはその下。
  声紋入りの設定パックは既定で封印（以前は平文の声紋が入っていた）。`asr_user_dir`・`*_settings_ex`（パスフレーズ）・
  `asr_engine_save_session_audio`、ホストのファイルを同じ方式で封印する `asr_file_seal` / `asr_file_unseal` を追加。
  ベンチアプリの保存した文字起こしと音声も封印して保存する（以前は平文）
- **配布パッケージは 3 種類**（`pack_distro.sh --flavor` / `pack_distro.ps1 -Flavor`、[BUILD.md](BUILD.md)）:
  `lib`（最小ライブラリ版、Python なし）・`python`（Python 版）・`bench`（ベンチアプリ同梱版、既定）。Linux x86_64 での大きさ（アーカイブ / 展開後）:
  `lib` 190 MB / 256 MB、`python` 190 MB / 257 MB、`bench` 266 MB / 517 MB（0.19.0 の LLM 同梱版は 405 MB / 721 MB）
- **テキスト処理の 2 段化**: 確定の正文を先に出し、文脈補正はそのあと（採られたら正文を出し直す。[TEXT_WORKER.md](TEXT_WORKER.md) §1.4）。
  確定から正文までの最大遅延: 開発機 2 コアで 10.4 → 3.0 秒（実機 0.18.0 では 16.7 秒だった）。補正の結果は同じ
- ライセンス表記: 同梱する Apache-2.0 の部品（ReazonSpeech Zipformer・sherpa-onnx・CAM++）のために `licenses/Apache-2.0.txt` を
  常に入れる（以前は LLM を入れないときに消していた）。llama.cpp / llm-jp / libgomp の表記は削除
- 声紋ストアの保存に失敗したとき、理由に Windows のエラー番号・CNG の NTSTATUS を付ける（実機の SecureStore 失敗の調査用）
- `benchmark/real_machine_check.py`: `asr_rtf` は最後の確定まで、`flush_rtf` は Flush（テキスト処理の完了待ち）まで。
  ケース `greedy`（`asr_beam_search=0`）を追加し、LLM のケースを削除

## 0.18.0 の変更（0.17.0 から）

- **ASR のデコーダを FP32 に**（`decoder-epoch-99-avg-1.onnx`、約 12 MB。INT8 は約 3 MB）。欠落（音があるのに文字が無い）の主因が
  デコーダの INT8 化だった。エンジン全体で欠落率が全データで減る（放送音声 5.19 → 4.10%、強い雑音 10.66 → 6.42%、合成会議 0.58 → 0.51%）。
  RTF・メモリはほぼ同じ（Peak RSS +6 MB）。字幕の省いた発声（感動詞・言い直し）も拾うため、字幕比の挿入は増える（[COVERAGE.md](COVERAGE.md) §9）
- 穴の聞き直しで、既に文字になった語を別の字で入れ直さない（「こじゃんとうまおじゃんとい」の重複）。放送音声 14.59 → 14.32%
- 新しいオプション `asr_speaker_split_sec`（既定 0 = 無効）: 確定を話者の切り替わり（segmentation-3.0、直前 10 秒を文脈）で分けてデコード
- 欠落の測定 `benchmark/coverage_bench.py`（データ組ごとの欠落・挿入・置換、欠落事例、RTF、Peak RSS）
- 修正: `llm_context` で、確定の補正（correction）の `llm_update` が出ないことがあった（補正の処理が確定の記録より先に終わったとき）

## 0.17.0 の変更（0.16.0 から）

- **欠落ガードを既定で有効**（`asr_redecode_gap_sec` = 1.2）。途中表示に出ていた句が確定で消える問題（確定の末尾の句をデコーダが落とす）を直した。
  会議の CER 12.80 → 12.02%、JVNV 11.47 → 11.18%、ASR の負荷 +7%（[CER_TARGET.md](CER_TARGET.md) §3）
- **文字起こしの欠落を起こさない仕組み**（[COVERAGE.md](COVERAGE.md)）: `vad_rescue_db`（既定 −45。VAD が見逃した音のある区間を確定にする）、
  `asr_hole_sec`（既定 0.35。確定の中の音のある穴を聞き直す）、`audit_log`（決定の監査ログ）。発話の間で音声が抜けた区切りの不具合と、
  早期確定の切れ目の先頭の無音（`asr_cut_lead_sec`）も直した
- **新しいオプション `final_postprocess`**（既定 `true` = 従来どおり）。`false` で FINAL は ASR の文字をすぐ出し、句読点・用語辞書・数字は正文化と一緒に NORMALIZED で届く
  （[POSTPROCESS.md](POSTPROCESS.md) §7）。最後に残る文は同じ
- ベンチ:
  - 途中の行を発話ごとに持ち、確定がその行を置き換える（文字が画面から消えない。複数マイクでは人ごとに並ぶ）。読む速さで打ち出す表示はやめ、届いたらすぐ出す
  - 確定は正文を最大 0.5 秒待ってから出す（行の書き換えは 1 回）。行ごとの遅れ（話し終わりから文字・正文化）と中央値・p90 のカード
  - リアルタイムの結果も コピー / TXT / SRT で保存
  - 文字起こし（直した文・話者）と音声をユーザーフォルダの `sessions\` に保存し、ファイルタブの「履歴」から次回の起動でも開いて ▶ で聞ける。`--no-save-transcripts` で保存しない
- Windows のパッケージ作成: cmake などの警告（標準エラー）で止まらない。pip が使えないとき（ホストの Python に SSL が無いなど）は、前に取った wheel で続ける（`-Offline` で明示も可）

## 0.16.0 の変更（0.15.0 から）

**ホストが気を付ける変更（ABI）**

- `AsrEvent` の末尾に `language`（`const char*`）が加わった（末尾への追加。古いホストはそのまま動く）。FINAL では、その確定を書き起こしたモデルの言語（既定 `ja`）。
- 文脈補正の「【】だけの結果」（代わりの候補なし）は、従来どおり `correction_options` が NULL。本当の提案は必ず選択肢の配列を持つので、NULL で見分けられる。
- 新しい会議（`reset_diarization`）でも、同音異義の利用者の選択は残る（`homophone_keep_evidence`、既定 ON）。従来どおり消すには `homophone_keep_evidence=0`。
- 構成ファイル（`configs/*.json`）から、読まれていなかった `"language": "ja"` を外した（`language` はエンジンのオプションになった）。

**直したこと**

- 先頭の欠落: 長い確定の先頭の句をデコーダが落とす場合（実機の会議で「点検のため停止中です。」が消えた）、その区間だけ別にデコードして戻す（`asr_head_gap_sec`、既定 1.2 秒、[CER_TARGET.md](CER_TARGET.md) §3）。

**新機能**

- 多言語の経路（[MULTILINGUAL.md](MULTILINGUAL.md)）: `asr_languages=en:<Zipformer のフォルダ>,…` で言語プロファイル（Zipformer＋その言語の後処理）を足し、
  日本語モデルが自信の無い 2 秒以上の確定だけ他の言語でもデコードして振り分ける。`language=<code>` で主モデルを日本語以外にすると日本語専用の段を使わない。
  他の言語のモデルは配布物に入れない（利用者が置く）。指定しなければ動作も速さも従来どおり。
- 同音異義の選択を会議・アプリの再起動をまたいで持ち越す: `asr_engine_homophone_evidence` / `asr_engine_add_homophone_evidence`（Python・C# も）。
- 話者の保留＋問い合わせ（`diarization_deferred=1`、既定 OFF）: 表示する話者を利用者の回答だけから決め、決まらない区間は「?」。尋ねる区間は
  `asr_engine_label_requests_json`、回答は `move_segment`（[SPEAKER_HOTWORD_PLAN.md](SPEAKER_HOTWORD_PLAN.md)。短い会議では既定の方式のほうが正答率が高い）。
- 統計 `language_decodes`・`head_restores`。

**ベンチアプリ**

- ファイル処理の文字を読む速さで伸ばして表示する（処理の速さは同じ）。最初の途中表示は 1.5 秒分の音声から。変わった行だけを書き換える。
- 文脈補正の「提案 N」は既定で隠す（「表示と保存」の「補正の提案を表示する」で出る）。出すときも、迷った箇所は【】ではなく色で示す。【】だけの結果は提案に入れない。

## 0.15.0 の変更（0.14.0 から）

**ホストが気を付ける変更（ABI の意味）**

- イベントの時刻（`t0_sec` など）は、`flush` / `reset` をまたいで**続く**ようになった（`continuous_time`、既定 ON）。
  `asr_engine_reset_diarization`（新しい会議）の後の最初のストリームだけが 0 から始まる。ファイルごとに 0 から始まる前提の
  ホストは、ファイルの合間に `reset_diarization` を呼ぶか `continuous_time=0` にする。`label_speaker` / `edit_final` などに渡す時刻も
  同じ軸になった。詳細は [ENGINE.md](ENGINE.md)「時刻の軸」。Python の `NativeStreamingAsr` は従来どおり（既定で OFF）。
- `punct_tidy`（既定 ON）: 句読点の前後の処理で、確定文の字が変わることがある（「、⁉」→「？」、語の途中の読点の除去、
  小数点の保持）。従来の出力が要るときは `punct_tidy=0`（[POSTPROCESS.md](POSTPROCESS.md)）。
- `ASR_EVENT_NORMALIZED` の `correction_options` に `"choices"`（同音異義の選択肢）が付く。読まないホストへの影響は無い。

**新機能**

- 同音異義語の選択と動的マスク推定（`asr_engine_homophones_json` / `asr_engine_choose_homophone`）、認識器なしで使える
  テキストコア（`asr_text_*`、Python `textcore.TextCore`、C# `AsrTextCore`）— [HOMOPHONE.md](HOMOPHONE.md)。
- 直した語を学ぶホットワードを、辞書での補完とマスク推定で選別・強さを決める方式に（`hotwords.learned`）— [SPEAKER_HOTWORD_PLAN.md](SPEAKER_HOTWORD_PLAN.md)。
- 話者台帳（`SpeakerBook`）: 利用者の訂正が声紋の再判定で打ち消されなくなった。
- 句読点・数字・正文化の後処理の見直し（小数点が 15 になる誤り、「三十分」、「夫婦原価」など）。
- ベンチアプリ: 選択肢の表示、スクロール位置の保持、1 画面のレイアウト（右ペインのタブ）。

**速さ・サイズ**

- 正文化を切った構成で文脈補正が全確定を聞き直していた問題を修正（会議の e2e RTF 0.062 → 0.035）。
- 配布物のかな漢字表をエンジンが読む部分だけに（10.5 → 7.1 MB、読み込み結果は一致を配布時に検査）。
- 配布時の検査に、テキストコア（複合語の確定・同音異義の選択）を追加。

## What ships

`scripts/pack_distro.sh` / `scripts/windows/pack_distro.ps1` /
`scripts/pack_distro_windows_cross.sh` (Linux → Windows x64 MinGW) stage:

```text
dist/sherpa-embed-asr/
  ベンチマーク起動.cmd       ★ ブラウザ版へのショートカット（Windows）
  asr-bench.cmd              suite UI ウィンドウ（→ console fallback）
  asr-bench-console.cmd
  asr-bench-web.cmd
  BENCH_README.md            エンドユーザー向け起動手順
  bin/                       native library + demos + asr_bundle_check / asr_optimize_model
  include/sherpa_embed_asr/    asr_c_api.h（C ABI。docs/LIBRARY.md）
  configs/                   asr_default.json（CPU・diarization OFF）+ OV opt-in configs
  models/                    default weights (no CC BY-NC suite samples)
  python/                    Windows: embeddable CPython + bench deps
                             Linux pack: harness wheel (optional)
  benchmark/                 suite UI + Zipformer factory + licenses
  testdata/fixtures/         short redistributable WAV (smoke / first run)
  LICENSE                    MIT（sherpa-embed-asr）
  licenses/                  THIRD_PARTY_NOTICES.md と各部品のライセンス
  docs/
  csharp/
  README.md
  QUICKSTART.md
```

Windows `pack_distro.ps1` calls `scripts/windows/pack_bench_runtime.ps1` to
stage the bench app and embed runtime. Pass `-SkipEmbed` to that helper only
when debugging pack layout without downloading CPython.

## Benchmark app

See [../benchmark/README.md](../benchmark/README.md) and `BENCH_README.md`
in the zip.

- Suite UI (console / wx / web) adapted from whisper-diarization-suite (**MIT**)
- ASR backend: **Zipformer** via `pipeline_factory` (`benchmark/zipformer_pipeline.py`)
- Runtime: embeddable **CPython 3.11** under `python\` (double-click; no system
  Python). Deps: `numpy` / `sounddevice` (mic). Audio files are decoded by the
  C++ library (no soundfile / PyAV). See `benchmark/requirements-dist.txt`.
  OpenVINO is not bundled. `provider` other than `cpu` fails init.
- Do **not** redistribute suite `samples/` (**CC BY-NC**)
- Diarization / speaker embedding ONNX ships with the default model set when
  packing with models. The ASR path is CPU ONNX Runtime.
- See `licenses/3dspeaker.NOTICE.txt` (3D-Speaker / Apache-2.0 family).
  Suite pyannote assets (CC BY 4.0) are not required for the default path.

## Models / eval audio

Default Windows/Linux pack includes the models the product configs load.
Operators can also run `fetch_models` on a target PC when rebuilding.
Do **not** vendor suite `samples/` (CC BY-NC).
Phase 7: [PHASE7_DIARIZATION.md](PHASE7_DIARIZATION.md).
Phase 8 DER: [PHASE8_DER_QUALITY.md](PHASE8_DER_QUALITY.md).

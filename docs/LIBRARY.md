# ライブラリとして組み込む（配布・互換性の約束）

sherpa-embed-asr を製品に組み込む人向けの約束ごと。ライセンスは **MIT**（`LICENSE`）。同梱する部品の表記は
`licenses/THIRD_PARTY_NOTICES.md`。モデル・データファイルのライセンスと再配布時の条件は
[MODEL_LICENSES.md](MODEL_LICENSES.md)。

## 公開している面

- **C ABI だけ**: `include/sherpa_embed_asr/asr_c_api.h`（インストールされるヘッダーはこれ 1 つ）。
  ライブラリが外に出す記号は `asr_*` の 86 個で、一覧は `cmake/abi_symbols.txt`。
- `include/` にある C++ のヘッダー（`engine.hpp` ほか）はエンジン内部のもので、その記号は出していない
  （インストールもしない）。C++ からは C ABI を呼ぶ。
- 言語バインディング: Python `sherpa_embed_asr`（pip 名も同じ。`pip install python/` / 配布物の wheel）、
  C# `SherpaEmbedAsr`（NuGet パッケージ。ネイティブライブラリは配布物の `bin/` から）。
- 使い方: CMake `find_package(sherpa_embed_asr)`（`sherpa_embed_asr::sherpa_embed_asr`）または
  `pkg-config sherpa-embed-asr`。例は `examples/c/transcribe.c`。

## 互換性

- C ABI は**増えるだけ**: 関数は消さない・引数を変えない。構造体（`AsrConfig` / `AsrEvent`）は末尾にだけ欄を足す。
  soname は `libsherpa_embed_asr.so.0`（0.x の間は同じ）。`find_package` は新しい版なら受け入れる。
  `python/tests/test_abi_surface.py` が、ヘッダー・出している記号・`cmake/abi_symbols.txt` の一致を確かめる。
- **構造体は大きさ付きの呼び出しで渡す**: `ASR_CONFIG_INIT(&cfg)` / `ASR_ENGINE_CREATE(&cfg, options)`
  （`asr_config_init_sized` / `asr_engine_create_sized` に `sizeof(AsrConfig)` を渡す）。ライブラリはその大きさ分しか
  読み書きしないので、古いヘッダーで作ったホストも新しいヘッダーで作ったホストも動く。`asr_config_init_defaults` /
  `asr_engine_create_ex` は同じ版のヘッダー前提（互換のため残す）。
- イベントの新しい欄は `ASR_EVENT_HAS(asr_event_struct_size(), 欄)` が真のときだけ読む。
- 版: 実行時 `asr_version()`、コンパイル時 `ASR_VERSION_MAJOR / MINOR / PATCH / STRING`（CMake の版と違えば
  ビルドが止まる）。

## エラー

失敗した呼び出しは `-1` を返し（ファイルの封印 `asr_file_seal` / `asr_file_unseal` はコードそのもの）、
`asr_engine_last_error_code` が理由を `AsrErrorCode` で返す。文章は `asr_engine_last_error`、名前は `asr_error_name`。

| コード | 意味 | ホストの対応の例 |
|---|---|---|
| `ASR_ERR_INVALID_ARGUMENT` (-2) | NULL・空・範囲外 | 呼び出しの誤り |
| `ASR_ERR_NOT_READY` (-3) | モデルが読めていない | 配置を確認（`asr_bundle_check`） |
| `ASR_ERR_BUSY` (-4) | 今はできない（イベントの中、ストリームが開いている） | flush / reset のあとにもう一度 |
| `ASR_ERR_NOT_FOUND` (-5) | ファイルが無い | 場所を選び直す |
| `ASR_ERR_IO` (-6) | 読めない・書けない | 権限・空き容量 |
| `ASR_ERR_FORMAT` (-7) | 種類が違う・壊れている・別の版／話者モデル | 別のファイルを選ぶ |
| `ASR_ERR_UNSUPPORTED` (-8) | この設定のエンジンでは無い機能（話者分離・声紋・テキスト処理） | 設定を変える |
| `ASR_ERR_CRYPTO_UNAVAILABLE` (-9) | この版は暗号化できない | 平文で保存するか、暗号化できる版を使う |
| `ASR_ERR_PASSPHRASE_REQUIRED` (-10) | パスフレーズで封印されている | パスフレーズを尋ねる |
| `ASR_ERR_ACCESS_DENIED` (-11) | パスフレーズ違い・別の利用者や PC・鍵が無い・改ざん | もう一度尋ねる／元の PC で開く |
| `ASR_ERR_INTERNAL` (-12) | ライブラリ内部の予期しない例外 | 報告 |
| `ASR_ERR_FAILED` (-1) | それ以外 | 文章を表示 |

成功しても警告が残ることがある（コードは `ASR_OK`、文章は `last_error`）。新しいコードが増えることがあり、
知らない負の値は `ASR_ERR_FAILED` として扱う。Python は `NativeError` / `SealedFileError`（`.code`, `.code_name`、
従来どおり `RuntimeError` / `OSError` の仲間）、C# は `AsrException`（`.Code`、`InvalidOperationException` の仲間）。

## 音声ファイル

`asr_audio_decode_file` / `asr_audio_decode_memory` がファイル（またはその中身）を float の PCM にする（エンジン不要。
C# は `AudioFile.Decode`、Python は `sherpa_embed_asr.audio_io.decode_audio`）。種類は中身で見分ける。

長い録音は `asr_audio_reader_open` / `_read` / `_status` / `_close` でブロック単位に読む（C# は `AudioFileReader`、
Python は `audio_io.AudioReader` / `iter_audio`）。PCM を全体で保持しない：

| 形式 | 読み方 | 保持するもの |
|---|---|---|
| WAV / FLAC / MP3 / CAF | ファイルから直接 | 1 ブロック分の PCM だけ（1 時間・48 kHz ステレオ WAV でピーク RSS 1357 MB → 40 MB） |
| Ogg Vorbis | 圧縮データからブロックごとにデコード | 圧縮データ（PCM の 1/10 以下）＋ 1 ブロック |
| M4A / AAC / WMA（Windows） | OS デコーダから 1 サンプルずつ | デコード済み 1 サンプル分 |

一括デコード（`asr_audio_decode_file`）も同じリーダーを最後まで読む実装で、サンプル・エラーは一致する。
入力は共通の検査を通る（1〜64 チャンネル、1 kHz〜768 kHz）。途中で切れた・壊れたファイルは末尾で ASR_ERR_FORMAT
（それまでのフレームは返る）。失敗と終端は保持され、以後の read は同じエラー／0 を返す。
Ogg は最終ページの EOS・ファイル終端一致・granule 位置とのサンプル数一致を確かめる。
つないだファイル（MP3 同士、Ogg Vorbis 同士）は最後まで読む。途中でサンプルレートが変わるものは `ASR_ERR_UNSUPPORTED`
（MP3 のチャンネル数の変化は先頭に合わせる）。data の長さが 0 のまま残った WAV（録音ソフトの異常終了）はファイルの終わりまで読む。

### 音声の完全性（Audio integrity）

`Transcriber.transcribe` / `finish` の `Transcript.integrity` が、そのストリームで文字起こしに欠けうるものをまとめる：

| キー | 意味 |
|---|---|
| `output_frames` | ファイル入力：リーダーが出したフレーム数（補完した無音を含む） |
| `source_frames` | ファイル入力：デコーダが出したフレーム数（`output_frames` − 補完無音） |
| `inserted_silence_sec` | OS デコーダが報告した時間の欠落を無音で埋めた秒数（時間軸を保つため） |
| `lost_head_sec` | エンジンが発話の先頭を保持できなかった秒数の合計（各 `Segment.lost_head_sec`） |
| `span_head_lost_sec` | 同上のエンジン統計 |
| `mix_cancelled_sec` | 複数チャンネルの平均で打ち消し合った秒数（逆相のチャンネルは自動で直す。残りは `input_mode=separate` で回避） |
| `input_repaired` | 修復した入力サンプル数（NaN など） |
| `session_audio_dropped` | セッション音声の上限で保存しなかったサンプル数 |
| `complete` | 上記（フレーム数を除く）がすべて 0。丸め前の値で判定（表示値は 3 桁に丸め） |

`transcribe(path)` はファイルを 10 秒（最大 4 MB）ずつ読む。

| 形式 | デコーダ |
|---|---|
| WAV / W64 / RF64 / AIFF（整数・浮動小数の PCM） | dr_wav |
| FLAC | dr_flac |
| MP3 | dr_mp3 |
| Ogg Vorbis | stb_vorbis |
| CAF（リニア PCM） | 自前（数十行） |
| M4A / MP4 / AAC / WMA | **Windows の Media Foundation**（OS のデコーダ。ファイルのみ）。他の OS では `ASR_ERR_UNSUPPORTED` |
| Ogg Opus | 非対応（`ASR_ERR_UNSUPPORTED`） |

デコーダはどれもパブリックドメイン / MIT-0 で、`third_party/audio_decoders` に版を固定して置く（LGPL / GPL なし）。
従来の libsndfile と比べて PCM・FLAC・AIFF・CAF は 1 サンプルも違わず、MP3 / Ogg Vorbis は別実装のため SNR 70〜140 dB
（同じ長さ）。Python のベンチアプリは、ライブラリが読めない形式（Windows 以外の M4A など）だけ PATH の `ffmpeg`
（利用者が入れたもの。同梱しない）を使う。

## 動作環境

| OS | 必要なもの |
|---|---|
| Linux x86_64 | **ビルドした機械の glibc / libstdc++ 以上**、**OpenSSL 3 の libcrypto**（`libcrypto.so.3`、暗号化した保存に使う） |
| Windows x64 | Windows 10 以降（暗号化は OS の CNG / DPAPI。OpenSSL は不要） |

Linux の下限はビルド環境で決まる。コード自体が求めるのは libstdc++ の GLIBCXX 3.4.29（GCC 11 以降。
`std::to_chars` / `from_chars` の浮動小数）だけで、glibc はビルドした機械の版になる。Ubuntu 24.04 でビルドすると
C23 の `strtol` などが入って glibc 2.38 以上が必要になる（この開発環境のビルドがそう）。Ubuntu 22.04 以降で動かす
配布用は Ubuntu 22.04 でビルドする。
`scripts/pack_distro.sh` は同梱する全バイナリから実際の下限を測り、マニフェスト（`requires`）に書き、
glibc 2.35 を超えると警告する。

sherpa-onnx の C API と onnxruntime は配布物の `lib/`（Windows は `bin/`）に同梱し、ライブラリは `$ORIGIN` から探す。
モデル（約 160 MB）は配布物の `models/` か `scripts/fetch_models.sh` / `fetch_models.ps1`。

## 環境変数（ライブラリが読むもの）

| 変数 | 意味 |
|---|---|
| `SHERPA_EMBED_ASR_ROOT` | 配布物のルート（モデル・設定の場所。`root=` オプションが優先） |
| `SHERPA_EMBED_ASR_USER_DIR` | 利用者フォルダ（`user_dir` オプションが優先。docs/STORAGE.md） |
| `LOCALAPPDATA` / `APPDATA` / `XDG_DATA_HOME` / `HOME` / `USERPROFILE` | 利用者フォルダの既定の場所 |

声紋 DB と較正の場所は**オプションだけ**で決まる（`voiceprint_store` / `voiceprint_calibration`）。以前は空のとき
`OED_PROFILES` / `OED_CALIBRATION` を読んでいたが、利用者の PC に残った変数で生体情報の読み書き先が変わらないよう
0.20.0 でやめた（ホストが使いたければ自分で読んでオプションに渡す。ベンチアプリはそうしている）。

声紋の登録・削除はエンジン無しの `asr_voiceprint_db_*`（Python `VoiceprintDb`、C# `VoiceprintDb`）で 1 人ずつ行える。
声紋はライブラリが利用者フォルダに暗号化して持ち、アプリはファイルを扱わない（[VOICEPRINT_DB.md](VOICEPRINT_DB.md)）。

## ライブラリがすること・しないこと

- 標準出力・標準エラーには書かない（監査ログは `audit_log` を指定したときだけ、本人だけが読める権限で）。
- 書き込むのはホストが指定した場所と利用者フォルダだけ（声紋 DB、設定パック、保存セッション、
  端末鍵 `<利用者フォルダ>/keys/device.key`: Windows 以外で初めて封印したとき）。
- スレッド: エンジンごとに確定・テキスト処理のスレッドを持つ（`parallel_workers`）。コールバックの規則は
  `asr_c_api.h` の `AsrEventCallback`。

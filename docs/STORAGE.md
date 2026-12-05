# 保存・暗号化・書き起こし途中データ（STORAGE）

ライブラリが利用者のデータを書く・読むときの**ただ一つの仕組み**。設定パック、保存セッション（書き起こし途中データ）、
声紋 DB はすべてここを通る。

## 層

| 層 | ファイル | 役割 |
|---|---|---|
| バイト列 | `src/byte_io.hpp` | リトルエンディアンの書き手 / 境界検査つき読み手。不正な長さは確保の前に失敗する |
| ファイル | `src/file_io.{hpp,cpp}` | UTF-8 パス（Windows はワイド）、上限つき全読み、本人だけ（0600 / フォルダ 0700）の一時ファイル→置き換え、途中フォルダの作成、平文の消去 |
| 暗号化 | `src/secure_blob.{hpp,cpp}` | AES-256-GCM の封印形式（下記）。鍵の出どころ 3 種 |
| 容器 | `src/archive.{hpp,cpp}` | 名前つきエントリの連結（`SEASET01` 設定、`SEASES01` セッション）。平文または封印 `SEASEC01` |
| 置き場所 | `src/user_dir.{hpp,cpp}` / `python/sherpa_embed_asr/storage.py` | 利用者フォルダの決め方（C++ と Python で同じ規則） |

声紋 DB（`SEAVPE01`）、設定パック、保存セッションは同じ暗号化・同じ書き込み関数を使う。以前は設定パックが独自の
入出力（`settings_pack_io.cpp`）と独自の権限処理を持っていた。

## 保存先

- 絶対パスはそのまま。**相対パスは利用者フォルダの下**（声紋 DB `voiceprint_store`、その鍵 `voiceprint_key_file`、
  設定パック、保存セッション、セッション音声 WAV）。
- 利用者フォルダ: オプション `user_dir`（JSON `storage.user_dir`）＞ 環境変数 `SHERPA_EMBED_ASR_USER_DIR` ＞
  - Windows `%LOCALAPPDATA%\sherpa-embed-asr`（無ければ `%APPDATA%`）
  - macOS `~/Library/Application Support/sherpa-embed-asr`
  - その他 `$XDG_DATA_HOME/sherpa-embed-asr`（既定 `~/.local/share/sherpa-embed-asr`）
- `asr_user_dir(user_dir, out, len)`（C）/ `AsrEngine.UserDir()`（C#）/ `sherpa_embed_asr.storage.user_dir()`（Python）で同じ答えが返る。
- 新しく作るフォルダは 0700、ファイルは 0600（POSIX）。

変更点: 以前は相対の `voiceprint_store` が実行時のカレントフォルダ基準だった。今は利用者フォルダ基準
（ホストが絶対パスを渡していれば変わらない。ベンチアプリは絶対パス）。

## 封印（暗号化）

```
magic[8] | key source u8 | cipher u8 (1 = AES-256-GCM) | 0 u16 | wrap_len u32 | wrap | nonce[12] | n u64 | 暗号文[n] | tag[16]
```
暗号文より前すべてが認証つき追加データ（AAD）。改ざん・切り詰め・別の種類のファイルは開かない。

| 鍵の出どころ | 使う場面 | 性質 |
|---|---|---|
| 1 DPAPI（Windows） | パスフレーズなし | この Windows ユーザーだけが開ける |
| 2 鍵ファイル（Windows 以外） | パスフレーズなし | 256 bit の鍵ファイル。アーカイブは `<利用者フォルダ>/keys/device.key`、声紋 DB は `<DB>.key`（従来どおり）。他人が読める権限なら開くのを拒否 |
| 3 パスフレーズ | パスフレーズを渡したとき | PBKDF2-HMAC-SHA256（600,000 回、塩 16 バイト）。**どの PC でも開ける**（持ち運び・別の人への受け渡し） |

## いつ封印するか

| ファイル | 既定 | 変える |
|---|---|---|
| 設定パック `SEASET01` | **声紋を含むときだけ**封印（この PC・この利用者）。含まなければ平文（持ち運べる） | パスフレーズ → どこでも開ける封印。`ASR_STORE_SEAL` → 声紋が無くても封印。`ASR_STORE_PLAIN` → 声紋があっても平文（ホストが自分で暗号化する場合） |
| 保存セッション `SEASES01` | **常に封印**（書き起こし・声の特徴・音声を含む） | パスフレーズ → どこでも開ける。`ASR_STORE_PLAIN` → 平文 |
| 声紋 DB `SEAVPE01` | `voiceprint_encrypt=1`（既定）で封印 | docs/VOICEPRINT_ENCRYPTION.md。エンジン無しで 1 人ずつ登録・削除するのは docs/VOICEPRINT_DB.md |
| ホストのファイル `SEAFIL01`（`asr_file_seal`） | 常に封印（端末鍵またはパスフレーズ） | ベンチアプリの保存した文字起こし・その音声がこれを使う |

以前は設定パックの声紋が**平文 OEDSTOR2**のまま入っていた（生体情報が本人権限だけで守られていた）。今は既定で封印。
別の PC へ移すときはパスフレーズを付けて書き出す。読み手は平文・封印のどちらも自動で見分ける。

## 保存セッション（書き起こし途中データ）

会議の途中で保存し、後で（別の PC でも）続きから書き起こせる。

| エントリ | 中身 |
|---|---|
| `manifest.json` | `schema = sherpa-embed-asr.session/1`、`session_end_sec`、`segments`、`audio_sec`、`speaker_model`、`components` |
| `transcript.bin` | 確定文（本文・正文・話者・文字時刻・相槌／重なり）と最新の話者付け替え |
| `speakers.bin` | 話者分離の状態: 話者の重心、区間ごとの声の特徴（埋め込み）、統合・名前・利用者が固定した区間、会話の平均。声紋識別ありなら識別の重ね合わせと登録話者の使用数 |
| `audio.pcm16` | 入力音声（`session_audio=1` のとき）。16 kHz モノ int16、セッション時刻の区間ごと（間の無音は持たない） |
| `options.json` / `dictionary.json` / `hotwords.txt` / `homophone_evidence.tsv` | テキスト設定（設定パックと同じ形） |

入れないもの: 声紋 DB（独自のファイル。古い状態で上書きしないため）、モデルの重み。

取込（`import_session`）:
- ストリームが開いていないこと（`flush` / `reset` の後）。
- すべてのエントリを検査してからエンジンを変える。壊れた・別の版・**別の話者モデルで作った**話者状態は拒否（何も変えない）。
- 書き起こし・話者・音声を置き換え、時刻軸を保存時の終わりから続ける（次のストリームの確定は保存した確定の後ろに並ぶ。
  `t0_unix` は取込時刻を基準にする）。
- 声紋識別ありのとき、識別セッション（oed）は保存しない。取込時に保存した各区間をいまの声紋 DB で観測し直す
  （利用者のラベルは声紋 DB に入っているので引き継がれる）。
- 話者分離が無いエンジンへ取り込むと話者状態は使わない（`last_error` に警告）。

### API

```c
ASR_API int asr_engine_export_session(AsrEngine* e, const char* path, int32_t flags, const char* passphrase);
ASR_API int asr_engine_import_session(AsrEngine* e, const char* path, int32_t flags, const char* passphrase);
ASR_API int asr_engine_save_session_audio(AsrEngine* e, const char* path);  /* 16 kHz モノ WAV（無音で時刻を合わせる） */
/* flags: ASR_SESSION_TRANSCRIPT 1 | SPEAKERS 2 | AUDIO 4 | SETTINGS 8（0 = すべて）| ASR_STORE_PLAIN */

ASR_API int asr_engine_export_settings_ex(AsrEngine* e, const char* path, int32_t flags, const char* passphrase);
ASR_API int asr_engine_import_settings_ex(AsrEngine* e, const char* path, int32_t flags, const char* passphrase);
ASR_API int asr_user_dir(const char* user_dir, char* out, int32_t out_len);
```

Python（`NativeStreamingAsr`）: `export_session(path, flags=0, passphrase=None)`、`import_session(...)`、`save_session_audio(path)`、
`export_settings(path, flags=0, passphrase=None)`、`import_settings(...)`、`user_dir()`。
C#（`AsrEngine`）: `ExportSession` / `ImportSession` / `SaveSessionAudio` / `ExportSettings(path, flags, passphrase)` /
`ImportSettings(...)` / `AsrEngine.UserDir()`。

オプション: `user_dir`（`storage.user_dir`、既定 `""`）、`session_audio`（`storage.session_audio`、既定 `false`。
1 時間で約 115 MB のメモリ）。

## ホストのファイル（`asr_file_seal` / `asr_file_unseal`）

ホストが自分で持つデータ（保存した文字起こし、その音声など）を、ライブラリと同じ封印・同じ鍵で書く。

```c
ASR_API int asr_seal_available(void);
ASR_API int asr_file_seal(const char* user_dir, const char* path, const void* data, int64_t n,
                          const char* passphrase, char* err, int32_t err_len);
ASR_API int asr_file_unseal(const char* user_dir, const char* path, const char* passphrase, void** out,
                            int64_t* n, char* err, int32_t err_len);   /* *out は asr_buffer_free で解放 */
```

Python: `sherpa_embed_asr.storage.write_sealed(path, data, key_dir, passphrase)` / `read_maybe_sealed(...)`
（封印されていない古いファイルはそのまま読む）。ネイティブライブラリか暗号化が無いときは、従来どおり本人だけが読める平文で書く。

**ベンチアプリ**（`benchmark/.../sessions.py`）: `sessions/<id>/session.json` と `audio.wav` を封印して保存する
（利用者フォルダの端末鍵）。以前の平文の保存はそのまま開け、次の保存で封印される。▶ の再生用には、開くときに
アプリの一時フォルダ（本人だけ、終了時に削除）へ平文の WAV を作る。

## モデル・辞書・設定の読み込み

モデル（句読点・正文化の n-gram と順位付け・話者の区切り）、かな漢字辞書、用語辞書、トークン表、設定 JSON、
声紋の較正・バンドルは、すべて `ReadModelFile`（`src/file_io.cpp`）で丸ごと読む。UTF-8 のパス（Windows は
ワイド文字）、上限 1 GB、エラーは「`<パス>: not found`」などの同じ形。以前は 13 か所が個別に `ifstream` で開いており、
声紋の較正（`voiceprint_calibration`）とバンドル（`voiceprint_bundle`、oed の読み込み）は Windows で日本語を含むパスを
開けなかった。句読点モデルは種類の判定と本体で 2 回開いていたのを 1 回にした。

## その他の書き込み

- 監査ログ（`audit_log`）: 確定の文字を含むので、本人だけが読める権限で開く（`OpenPrivateFile`、Windows はワイド文字のパス）。
  開けなければ起動時の警告に出す。パスはそのまま（相対ならカレントフォルダ。診断用のため利用者フォルダには寄せない）。

## 試験

- `tests/cpp/unit_tests.cpp`: 封印（パスフレーズ・端末鍵・誤り・改ざん・種類違い）、`byte_io` の不正長、セッション音声の区間と WAV、
  書き起こし・話者帳のバイト往復、利用者フォルダ。
- `benchmark/tests/test_sessions.py`: ベンチの保存が封印され、一覧・開く・▶ が動き、古い平文も開けて次の保存で封印される。
- `python/tests/test_storage.py`: 実モデルでセッションを半分まで書き起こして保存 → 別エンジンへ取込 → 書き起こしと話者が一致 →
  残りを流すと保存分の後ろに続く。設定パックの平文／パスフレーズ／端末鍵。

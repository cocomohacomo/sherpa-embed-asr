# 声紋 DB の暗号化と個別抹消

声紋 DB（`voiceprints.oed`）は、登録した話者の声の特徴量（生体情報）と名前を持つ。
C++ エンジンが**常に暗号化して**書き、読むときに改ざんを検出する。
平文での保存は、ホストアプリが `voiceprint_encrypt=0` を明示したときだけ。

## 1. 方式

| 項目 | 内容 |
|---|---|
| 暗号 | **AES-256-GCM**（認証付き暗号。中身の秘匿と改ざん検出を同時に行う） |
| 実装 | OS の暗号モジュールだけを使う（自作の暗号処理なし）: Windows は **CNG**（bcrypt.dll）、Linux は **OpenSSL 3 libcrypto** |
| 鍵 | 保存のたびに新しい 256 bit の**データ鍵**と 96 bit のノンスを OS の乱数（`BCryptGenRandom` / `RAND_bytes`）で作る。ノンスの再利用は起きない |
| データ鍵の保護（Windows） | **DPAPI**（`CryptProtectData`、現在のユーザー、固有のエントロピー付き）で包んでファイルのヘッダに入れる。**同じ PC の同じ Windows ユーザーだけ**が開ける。別の PC・別のユーザーにファイルをコピーしても開けない。鍵ファイルは無い |
| データ鍵の保護（Linux） | 256 bit の**マスター鍵**（`<DB>.key`、初回に作成、0600）で AES-256-GCM により包む。鍵ファイルが本人以外に読める権限・別ユーザーの所有なら**開くのを拒否**する。`voiceprint_key_file` で別の場所（例: 取り外し可能な媒体、鍵管理の仕組みが置くファイル）にできる。初回の作成は `<鍵ファイル>.lock` の排他のもとで一時ファイルから置き換えるので、同時に起動した複数のプログラムも同じ鍵を使い、途中で落ちても壊れた鍵は残らない |
| 認証の範囲 | ヘッダ全体（形式・鍵の種類・包んだ鍵・ノンス・長さ）を付加データとして認証。1 バイトでも変えると開けない |
| 書き込み | `<DB>.tmp` に書いて flush してから置き換える（途中で落ちても壊れない）。POSIX は 0600 |
| メモリ | 平文の DB とデータ鍵は使い終わったら消去する（`SecureZeroMemory` / `OPENSSL_cleanse`） |
| 文字コード | Windows はワイド文字の API でファイルを開く（日本語のユーザー名のフォルダでも動く） |

ファイル形式（リトルエンディアン）:

```
"SEAVPE01" | 鍵の種類 u8（1 = DPAPI, 2 = 鍵ファイル）| 暗号 u8（1 = AES-256-GCM）| 予備 u16
| 包んだ鍵の長さ u32 | 包んだ鍵 | ノンス 12 | 平文の長さ u64 | 暗号文 | タグ 16
```

平文は従来の OEDSTOR2（形式は変えていない）。暗号化の処理は設定パック・保存セッションと共通（`src/secure_blob.cpp`、
[STORAGE.md](STORAGE.md)）。相対パスの `voiceprint_store` / `voiceprint_key_file` は利用者フォルダ（`user_dir`）の下。

## 2. 読み込みの扱い

| 状況 | 動き |
|---|---|
| ファイルが無い | 空の DB で始める |
| 暗号化された DB | 復号して読む |
| 以前の暗号化していない DB（OEDSTOR2） | 読み込んで、**その場で暗号化して書き直す**（警告に「encrypted the existing unencrypted store」） |
| 開けない（別のユーザー・別の PC・鍵が違う・改ざん・破損） | 空の DB で始め、警告に理由を出す。**そのファイルは上書きしない**（保存は拒否）。元の環境で開けば読める |

## 3. 個別の抹消

- C API: `asr_engine_voiceprint_delete(engine, speaker_id)`。その話者の全サンプルを DB から消し、**すぐにファイルを書き直す**（暗号化して）。
  Python `NativeStreamingAsr.delete_voiceprint(id)`、C# `AsrEngine.DeleteVoiceprint(id)`。
- エンジン無し: `asr_voiceprint_db_delete(db, id)`（1 サンプルだけなら `asr_voiceprint_db_remove_sample`）。
  登録・名前の変更も 1 人ずつその場で書く（[VOICEPRINT_DB.md](VOICEPRINT_DB.md)）。
- ベンチアプリ: 「声紋」タブの登録一覧で、話者ごとの「抹消」ボタン（確認のあと消す）。
- 今の会議で既にその名前が付いた発話は名前を保つ。次の識別からは使われない。
- 暗号化した DB を書き直すので、消した特徴量は新しいファイルには残らない（鍵も保存ごとに新しい）。

## 4. 設定

| 設定（options 文字列 / JSON） | 既定 | |
|---|---|---|
| `voiceprint_encrypt` / `voiceprint.encrypt` | `1` | `0` で平文（明示したときだけ。推奨しない） |
| `voiceprint_key_file` / `voiceprint.key_file` | `""`（= `<DB>.key`） | Linux のマスター鍵の場所。Windows では使わない（DPAPI） |

暗号の仕組みが無いビルド（Linux で OpenSSL が見つからないとき）は、`voiceprint_encrypt=0` でない限り**保存を拒否**する（平文にはしない）。

## 5. ベンチアプリ

- 置き場所: `%LOCALAPPDATA%\sherpa-embed-asr\voiceprints.oed`（Linux は `~/.local/share/sherpa-embed-asr/`、鍵 `voiceprints.oed.key`）。
- Python の参照実装（C++ ライブラリが無いときだけ使う oed）は暗号化しない。配布物は常に C++ エンジン。

## 6. 確かめたこと

- C++ 単体テスト: 往復、保存ごとに別のバイト列、ヘッダ・本文・タグの 1 バイト改ざんの検出、別の鍵では開けない、他人に読める鍵ファイルの拒否、平文 DB の読み込み。
- ベンチ（実エンジン）: 2 人登録 → ファイルが `SEAVPE01` で名前・ID が現れない → 開き直して 2 人 → 1 人抹消 → 開き直して 1 人 → 改ざんすると開かず、上書きもしない。
- Windows（CNG + DPAPI）の部分は mingw でコンパイルまで確認。**実機での動作確認は [CURSOR_PACKAGE.md](CURSOR_PACKAGE.md) の手順 5** で行う（別ユーザーで開けないことを含む）。

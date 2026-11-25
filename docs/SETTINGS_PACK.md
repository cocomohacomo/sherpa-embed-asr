# 設定パック（SEASET01）— 辞書・声紋・音声ほかの単一ファイル

ホストが持っていた設定断片を、ライブラリが **1 ファイル**にまとめて保存・読み戻す。
モデル重み（ONNX / GGUF / punct.bin 等）は含めない。

## ファイル形式 `SEASET01`

リトルエンディアンの連結アーカイブ（ZIP 非依存、`src/archive.cpp`。保存セッション `SEASES01` と同じ容器）。
書き込みは一時ファイルへ出してから置き換える。長さがファイルを超える、名前が空・重複・制御文字、末尾に余りバイトが
あるファイルは拒否する。512 MB を超えるファイルは読まない。パックは本人だけが読める権限で書く（POSIX では 0600）。

**封印**（[STORAGE.md](STORAGE.md)）: 声紋を含むパックは既定で `SEASEC01` に封印する（この PC・この利用者だけが開ける）。
パスフレーズを付けると別の PC でも開ける封印になる。`ASR_STORE_PLAIN` で平文、`ASR_STORE_SEAL` で声紋が無くても封印。
読み手は平文・封印を自動で見分ける。相対パスは利用者フォルダの下。

書き出しで声紋を入れる条件: 登録済みの声紋が 1 件以上あり、ストアが開けていること。
ストアが開けない（DPAPI の鍵が無い、改変）ときは、空の一覧を書き出すと取込先の声紋を消してしまうので、書き出し全体を失敗させる。

| オフセット | 内容 |
|---|---|
| 0 | magic `SEASET01`（8 バイト） |
| 8 | `uint32` version（= 1） |
| 12 | `uint32` エントリ数 N |
| … | 各エントリ: `uint16` 名長、名前 UTF-8、`uint64` データ長、データ |

### エントリ（いずれも任意。無いものはスキップ）

| 名前 | 内容 |
|---|---|
| `manifest.json` | `{schema,version,library_version,created_unix,components[]}` |
| `options.json` | スキーマ準拠の上書き（`asr_options_dump` 相当）。モデルパス系は空にして相対／既定に任せる |
| `dictionary.json` | 用語辞書（suite JSON） |
| `hotwords.txt` | ライブ用語（1 行 1 語、`term` / `term:score`） |
| `homophone_evidence.tsv` | 同音異義の利用者証拠 |
| `speakers.json` | 話者表示名 `[{id,name,...}]`（`speakers_json` と同形） |
| `voiceprints.oed` | OEDSTOR2（パックごと封印される。取込後にローカルの暗号化ポリシーで声紋 DB へ再保存） |

`audio.*`（ゲイン・HPF 等）は `options.json` に入る。マイクデバイス名はホスト側（C ABI 外）。

## C API

```c
enum {
  ASR_SETTINGS_OPTIONS   = 1,
  ASR_SETTINGS_DICTIONARY = 2,
  ASR_SETTINGS_HOTWORDS  = 4,
  ASR_SETTINGS_HOMOPHONE = 8,
  ASR_SETTINGS_SPEAKERS  = 16,
  ASR_SETTINGS_VOICEPRINTS = 32,
  ASR_SETTINGS_ALL = 63
};

/* 現在のエンジン状態を path に書く。成功 0、失敗 -1（last_error）。 */
ASR_API int asr_engine_export_settings(AsrEngine* e, const char* path, int32_t flags);

/* path をエンジンへ適用。成功 0。options の一部は次回 create 向けに警告する。 */
ASR_API int asr_engine_import_settings(AsrEngine* e, const char* path, int32_t flags);

/* パスフレーズつき（NULL = なし）。flags に ASR_STORE_PLAIN / ASR_STORE_SEAL を or できる。 */
ASR_API int asr_engine_export_settings_ex(AsrEngine* e, const char* path, int32_t flags, const char* passphrase);
ASR_API int asr_engine_import_settings_ex(AsrEngine* e, const char* path, int32_t flags, const char* passphrase);
```

### 取込時の反映

| エントリ | 動作 |
|---|---|
| hotwords | `set_hotwords`（次の確定からデコーダへ）。ファイルが無いときは今の一覧を残す |
| homophone | 証拠を**差し替え**（足し込みではない）。テキスト処理が無いエンジンでは取込全体を失敗させ、他の項目は変えない |
| speakers | 各 `id` に `rename_speaker`。JSON が壊れていたら取込全体を失敗させる。名前を付けられなかった id は `last_error` |
| dictionary | メモリ上の辞書を差し替え、デコーダ用ホットワードと訂正の再デコード用ホットワードを更新する |
| voiceprints | 平文を検証してから読み、設定中の `voiceprint_store` へ暗号化して保存。保存に失敗したらメモリ上の声紋を元に戻す。声紋が無いエンジンでは取込全体を失敗させ、他の項目は変えない。今のストアが開けない（別の利用者・PC のもの、改変）ときは上書きせず失敗する |
| options | 実行時に変えられるキーだけ `set_options`。それ以外は `last_error` に「エンジンを作り直す」旨（最大 8 件のキー名） |

## 含めないもの

- Zipformer / VAD / CAM++ / punct / seibunka の学習済み重み
- GGUF / llama
- 会議の音声・書き起こし全文（保存セッション `SEASES01`、[STORAGE.md](STORAGE.md)）

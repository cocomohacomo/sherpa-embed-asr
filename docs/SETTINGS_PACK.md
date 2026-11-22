# 設定パック（SEASET01）— 辞書・声紋・音声ほかの単一ファイル

ホストが持っていた設定断片を、ライブラリが **1 ファイル**にまとめて保存・読み戻す。
モデル重み（ONNX / GGUF / punct.bin 等）は含めない。

## ファイル形式 `SEASET01`

リトルエンディアンの連結アーカイブ（ZIP 非依存）。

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
| `voiceprints.oed` | **平文 OEDSTOR2**（機種横断用。取込後にローカルの暗号化ポリシーで再保存） |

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
```

### 取込時の反映

| エントリ | 動作 |
|---|---|
| hotwords | `set_hotwords`（次の確定からデコーダへ） |
| homophone | `add_homophone_evidence` |
| speakers | 各 `id` に `rename_speaker` |
| dictionary | メモリ上の辞書を差し替え＋デコーダ用ホットワード行を更新 |
| voiceprints | 平文を読み、設定中の `voiceprint_store` へ暗号化して保存 |
| options | 実行時変更可能なキーだけ `set_options`。それ以外は `last_error` に「再作成時に config= で渡す」旨 |

## 含めないもの

- Zipformer / VAD / CAM++ / punct / seibunka の学習済み重み
- GGUF / llama
- 会議の音声・書き起こし全文（別のアーカイブにする）
- DPAPI 依存のままの暗号化声紋だけを「持ち運び形式」にすること（パック内は平文 OEDSTOR2）

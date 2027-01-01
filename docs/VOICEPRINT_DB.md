# 声紋 DB をライブラリで管理する（個別登録・個別削除）

声紋（登録した話者の声の特徴量と名前）は**ライブラリが持つ**。アプリは「誰を登録する・名前を変える・
使わない・消す」を 1 人ずつ指示するだけで、ファイルの置き場所・暗号化・同時に開いた人どうしの整合は
ライブラリが受け持つ。暗号化の方式は [VOICEPRINT_ENCRYPTION.md](VOICEPRINT_ENCRYPTION.md)。

## 1. 2 つの入口

| 入口 | 使う場面 |
|---|---|
| **`asr_voiceprint_db_*`**（エンジン無し） | 登録画面・管理画面。認識エンジンを起動しなくてよい。声紋識別を切っていても使える |
| `asr_engine_*`（エンジンの中） | 認識しながら名前を付ける（`label_speaker` など）、その場で登録・削除する |

どちらも同じファイル（`voiceprint_store`）を読み書きする。1 つのファイルを複数のハンドル・エンジン・プロセスが
同時に開いていてもよい（§4）。

## 2. エンジン無しの API（C ABI）

```c
AsrVoiceprintDb* db = asr_voiceprint_db_open("user_dir=...;voiceprint_store=voiceprints.oed");
asr_voiceprint_db_enroll_file(db, "yamada.wav", "yamada", "山田");   /* 追加した区間の数 */
asr_voiceprint_db_list(db, buf, sizeof buf);                        /* [{"id","name","samples","seconds","status"}] */
asr_voiceprint_db_rename(db, "yamada", "山田太郎");
asr_voiceprint_db_set_active(db, "yamada", 0);                      /* 識別に使わない（消さない） */
asr_voiceprint_db_delete(db, "yamada");                             /* その人の全サンプルを消す */
asr_voiceprint_db_close(db);
```

| 関数 | 内容 |
|---|---|
| `open(options)` | エンジンと同じ名前のオプション。`voiceprint_store`（既定 `voiceprints.oed`、相対パスは利用者フォルダの下）、`user_dir`、`voiceprint_encrypt`、`voiceprint_key_file`、`root`、`embedding_model`（登録に使う話者モデル。最初の登録で読む）。NULL を返すのはメモリ不足のときだけ |
| `status` | `ASR_OK`、または開けないファイル（別のユーザー・別の PC・鍵が無い・改ざん）で `ASR_ERR_ACCESS_DENIED` |
| `path` | ファイルの絶対パス |
| `list` / `get(id)` | 全員の一覧 / 1 人の詳細（`sample_list` にサンプルごとの `id`・`source`・`seconds`・`state`）。`get` は居なければ `ASR_ERR_NOT_FOUND` |
| `enroll(pcm, n, sample_rate, id, name)` | モノラル float PCM（何 Hz でもよい。16 kHz に変換）。無音を除いて 3 秒ごとに 1 サンプル。同じ `id` なら追加。戻り値は追加したサンプル数 |
| `enroll_file(path, id, name)` | 音声ファイル（`asr_audio_decode_file` と同じ形式）。複数チャンネルは平均 |
| `delete(id)` | その人を全サンプルごと消す |
| `remove_sample(id, sample_id)` | 1 サンプルだけ消す（最後の 1 つならその人も消える） |
| `rename(id, name)` / `set_active(id, 0/1)` | 表示名 / 識別に使うか |
| `reload` | ファイルを読み直す（他の変更は各呼び出しの前に自動で読む） |
| `last_error` | 直前の失敗の理由 |

戻り値: 0 以上（成功・数・JSON の長さ）、失敗は負の `AsrErrorCode`。JSON のバッファは `asr_engine_stats_json` と同じ規則。

- **各変更はその場でファイルに書く**（暗号化して、一時ファイル経由で置き換え）。書けなかったときは変更前に戻る
  （中途半端に登録されたり、消えたりしない）。
- 登録に使う話者モデルはエンジンと同じものにする（既定はどちらも CAM++）。別のモデルで登録した声紋には追加できない（§7）。
- 開けないファイルは空に見え、**上書きしない**（変更はすべて `ASR_ERR_ACCESS_DENIED`）。元の PC・ユーザーで開けば読める。

ラッパー:

```python
from sherpa_embed_asr import VoiceprintDb
with VoiceprintDb() as db:                      # <利用者フォルダ>/voiceprints.oed
    db.enroll_file("yamada", "yamada.wav", "山田")
    db.enroll("sato", pcm, 48000, "佐藤")        # numpy の float32
    print(db.list(), db.get("yamada"))
    db.delete("sato")
```

```csharp
using var db = new VoiceprintDb();               // "voiceprint_store=...;user_dir=..." も渡せる
db.EnrollFile("yamada", "yamada.wav", "山田");
Console.WriteLine(db.List());
db.Delete("yamada");
```

エラーは Python が `NativeError`（`code_name`）、C# が `AsrException`（`Code`）。

## 3. エンジン側の変更

`voiceprint_store` を指定したエンジンでは、声紋を変える操作は**その場で書く**ようになった。

| 操作 | 以前 | 今 |
|---|---|---|
| `asr_engine_enroll_speaker` | メモリだけ（`voiceprint_save` で書く） | すぐ書く。書けなければ登録しない（-1） |
| `asr_engine_voiceprint_delete` | すぐ書く | 変わらず |
| `label_speaker` / `reject_speaker` / `unlabel_speaker` | メモリだけ | すぐ書く（書けなかった分は次の保存で書く） |
| `asr_engine_voiceprint_save` | 書く | 書く（別の場所への複製や、書けなかった分の再試行に使う） |
| `asr_engine_voiceprint_reload`（新規） | — | ファイルを読み直す |

開けなかったファイル（§2）を指定したエンジンは、従来どおり登録・名前付けをメモリだけで行い、ファイルは触らない。

## 4. 複数で 1 つのファイルを使うとき

各ハンドル・エンジンは、最後に読んだか書いたときのファイルの指紋（長さとハッシュ）を覚えている。

- 変更する前に指紋を比べ、他が書き換えていれば**読み直してから**自分の変更を加えて書く。
  他の人の登録・削除を上書きで消さない。
- エンジンはこれに加えて `asr_engine_reset` / `asr_engine_reset_diarization` のときにも読み直す
  （次の録音・ファイルから、管理画面で登録した人を識別する）。すぐ反映したいときは `asr_engine_voiceprint_reload`。
- エンジンに書けていない名前付けが残っている間（ファイルが無い、書き込みに失敗した）は読み直さない
  （自分の変更を捨てない）。その場合は従来どおり、次の保存が他の変更より後勝ちになる。
- 書き込みは `<store>.lock` の OS ファイルロック（Windows `LockFileEx`、他 `flock`）を取って行う。
  登録・削除は「ロック → 最新を読み直す → 変更 → 書く」を 1 つにするので、別プロセスがほぼ同時に
  変更しても両方残る。ロックはプロセスが落ちれば OS が外す（古いロックは残らない。`.lock` ファイル自体は
  置いたままでよい）。他が 10 秒以上書き続けているときは `ASR_ERR_BUSY`（"busy: …"）で失敗し、何も書かない。
- 一時ファイルは書き手ごとに別名（`<store>.<pid>.<n>.tmp`）なので、同時に書いてもファイルは壊れない。

## 5. ベンチアプリ

声紋タブは声紋識別が OFF のときも、ライブラリの DB で一覧・登録（ファイル / マイク）・削除ができる
（`zipformer_pipeline.py` の `_library_voiceprints`）。識別を ON にして起動したエンジンは同じファイルを読む。
識別 ON のときは従来どおりエンジン経由（その場で書く）。

## 6. 一緒に直したもの

- **サンプル ID の重複**: DB を読み込んだ後に追加したサンプルが、読み込んだサンプルと同じ ID（`c1` …）になっていた。
  1 サンプルの削除（名前付けの取り消しを含む）で、同じ ID の別のサンプルまで消えた。読み込み後は既存の最大の
  番号から続ける（`third_party/oed/src/store.cpp`、形式は不変）。
- 声紋 DB の読み込み・保存・ロック・暗号化の処理がエンジン（`IdentifyingClusterer`）に散らばっていたのを
  `src/voiceprint_db.{hpp,cpp}`（`VoiceprintDb`）に集め、エンジンとエンジン無しの API で共有した。
  登録用の区間の切り出し（`EnrollWindows`）と一覧の JSON も同じところに置いた。
- `asr_engine_voiceprint_delete` などの失敗の `AsrErrorCode`: 居ない話者は `ASR_ERR_NOT_FOUND`、開けない DB は
  `ASR_ERR_ACCESS_DENIED`（以前はどちらも `ASR_ERR_FAILED`）。

## 7. 話者モデルを替えたとき

声の特徴量は、同じ話者モデルどうしでしか比べられない。別のモデルの声紋と比べても値は出る（多くのモデルは同じ 192 個）ので、
黙って違う人の名前が付くことがある。そこで、声紋のファイルに**どのモデルで作ったかの印**を付け、使う前に確かめる（`src/speaker_model_id.cpp`）。

- 印は、決まった 3 秒の音に対するモデルの答え（特徴量）。ファイル名には頼らないので、同じ名前で中身を替えても分かる。
  類似度 0.98 以上を同じモデルとみなす。実測: CAM++ の分割版と分割前 1.00、CAM++ 中英版 0.17、ERes2NetV2 0.03、
  重みに 1% の乱れを加えた CAM++ 0.97（0.3% なら 0.996 で同じ扱い）
- 印の無い以前のファイルは、以前に同梱していた CAM++（3D-Speaker の中国語モデル）で作ったものとして扱う。以前から別のモデルで登録していた場合は、登録し直しが要る

**2027-01-02 に同梱のモデルを `campplus_ja_k2.onnx`（日本語で学習し直した CAM++）へ替えた。** それより前に登録した声紋は「違うモデルの声紋」になり、登録し直しが要る。

違うモデルの声紋だったとき:

| 入口 | 動き |
|---|---|
| エンジン | 誰も登録されていないものとして動く（話者分離は続く）。`init_warnings` に `voiceprint_store: … another speaker model …`。ファイルは変えない。`voiceprint_reload` は `ASR_ERR_ACCESS_DENIED` |
| `asr_voiceprint_db_*` | 一覧・名前の変更・削除はできる。登録は `ASR_ERR_ACCESS_DENIED` で断る（2 つのモデルの声紋を混ぜない） |
| 設定パックの取り込み | `ASR_ERR_UNSUPPORTED` で断る。ほかの設定も変えない |

直し方: 全員を削除して登録し直すか、別の `voiceprint_store` を指定して登録する。全員を削除したファイルは、新しいモデルでそのまま使える。

話者モデルを替えるときの注意: 既定（`embed_backend=trunk`）では、`embedding_model` ではなく `trunk_model` / `head_model` が使われる。

テスト: `python/tests/test_voiceprint_db.py`（個別の登録・削除、2 つのハンドルの整合、開けない DB を上書きしない、
エンジンとの共有）、`benchmark/tests/test_voiceprint_secure.py`（識別 OFF での登録・削除）。

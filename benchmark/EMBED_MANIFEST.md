# 組み込み配布マニフェスト

1 フォルダ（zip）で他アプリへ載せるときの同梱 / 除外一覧。
PyPI や PyInstaller は必須ではない。

## 前提（オフライン実行機）

- **実行機はネットワークなし**。Hugging Face Hub 等へ落ちない。
- そのため配布 zip / フォルダに **モデル同梱は既定かつ必須**。
  - ASR OpenVINO IR（既定 `models/whisper-large-v3-turbo-ov-int8/`）
  - 話者分離 ONNX（`models/diarization/` 配下の 2 ファイル）
- `scripts/pack_embed.py` は上記が欠けると **失敗**する
  （欠陥のあるオフライン配布を黙って通さない）。
- 実行時にモデルを取得する経路は持たない（Hub のコードも依存も無い）。
  欠落時は `ModelNotReadyError` で置き場所を示す。

**混同注意:** `ov_cache/`（UHD 開発機のコンパイルキャッシュ）は
同梱しない。一方で **モデル本体（IR / ONNX）は必ず同梱する**。
IR の有無判定は `ov_cache` 内の `.xml` を数えない。

## 製品既定（配布先の実行設定）

| 項目 | 値 | 備考 |
| --- | --- | --- |
| ASR | OpenVINO `whisper-large-v3-turbo` int8 IR | `windows_iris_xe()` |
| 切窓 | `decode_layout=boundary`、目標 30 秒 | `timeline_seconds=30`。ASR は窓 1 枚ごとの固定費が大きく、30 秒で UHD でも実時間に追いつく |
| GPU beam | 1 | エンジンが GPU 時に強制。設定の 5 は CPU 用 |
| CPU / CT2 beam | 5 | |
| carry_prompt | True | 前の窓の本文を次の窓へ渡す。対話 4 本のマイク経路で CER 0.2850 → 0.2732 |
| 辞書注入 | 既定オフ | アプリが明示載せるときだけ |
| 縮退 | `load_shedding_seconds=90` | 実時間で 90 秒遅れたら再復号をやめ、180 秒で話者分離も省く。普段は動かない |
| 話者の追従 | `speaker_memory=50` | 長い会議で声の変化に追う。対話 1 の DER は 0 / 50 で同じ 0.120 |
| マイクのつなぎ直し | 5 分まで | 途切れた間は無音で埋めて時刻を保つ。WDM-KS は名前で指定したときだけ |

## 入れるもの

| 区分 | パス例 | 備考 |
| --- | --- | --- |
| OpenVINO IR（必須） | `models/whisper-large-v3-turbo-ov-int8/` | int8 IR + tokenizer。`ov_cache/` は含めない |
| 話者分離 ONNX（必須） | `models/diarization/segmentation-community-1.onnx` | community-1 |
| 話者分離 ONNX（必須） | `models/diarization/embedding_encoder.onnx` | embedding |
| 埋め込みの全結合層（任意） | `models/diarization/resnet_seg_1_weight.npy`・`resnet_seg_1_bias.npy` | `speaker_embedding="community1"` のときだけ必要。置いてあれば pack が入れる |
| Python と依存 | `python/`（`--python-embed` のとき） | embeddable Python 3.12 に、このパッケージと依存（sounddevice を含む）を入れたもの。VC++ ランタイム（`msvcp140.dll` など）も置く。実行機に Python も wheel も要らない |
| パッケージ | `whisper_diarization_suite` | `pip install` 済み、または src |
| 句読点 | パッケージ内 `data/punctuation.crfsuite` | ホイール同梱 |
| VAD | パッケージ内 `data/silero_vad_v6.onnx` | ホイール同梱（Silero VAD v6、MIT。表記は `data/silero_vad.LICENSE.txt`） |
| 目印 | `wds_manifest.json` または `.wds_root` | インストールルート検出用 |
| 起動 | `wds.cmd` | `WDS_INSTALL_ROOT` とモデルの場所。`python/` があればそれで起動する |
| ベンチマーク | `wds-bench.cmd` | ダブルクリックでベンチマークアプリのウィンドウ（wxPython。動作条件と不足するスペック・ファイル・マイクテスト・リアルタイム・レポート）。サーバーもブラウザも使わない。wxPython が無ければコンソール版 |
| ベンチマーク（コンソール版） | `wds-bench-console.cmd` | 同じ機能をコマンド プロンプトのメニューで |
| ベンチマーク（ブラウザ版） | `wds-bench-web.cmd` | 同じ機能をブラウザで（`127.0.0.1` で待ち受ける。ブラウザからの接続が止められた PC では使えない） |
| 手順 | `EMBED_USAGE.md` | pack が出力。他アプリ向け最短例 |
| 設定一覧 | `EMBED_PARAMETERS.md` | `docs/EMBED_PARAMETERS.md` の写し。組み込み側で設定できるパラメータの全部 |

## 入れないもの

| 対象 | 理由 |
| --- | --- |
| 開発機の `ov_cache/`（UHD 向け） | Iris Xe ではヒットしない。実行機で warm |
| HF の変換前ウェイト（Kotoba / Whisper 素の重み） | 実行は IR のみで足りる。IR フォルダは許可リスト（`.xml`・同名 `.bin`・`.json`・`.txt`・ライセンス）で複写する |
| CT2 / faster-whisper モデル | optional extra。既定 GPU 経路では不要 |
| `samples/` の対話音声 | CC BY-NC 4.0。再配布に混ぜない |
| Intel Graphics ドライバ本体 | OS 側で入れる。版は manifest に記載 |

## 環境変数

| 変数 | 意味 |
| --- | --- |
| `WDS_INSTALL_ROOT` | 配布フォルダのルート |
| `WDS_OPENVINO_MODEL_DIR` | OpenVINO IR ディレクトリ |
| `WDS_DIARIZATION_MODEL_DIR` | 話者分離 ONNX ディレクトリ |
| `WDS_CT2_MODEL_DIR` | CT2 フォールバックのモデル（使うときだけ同梱） |

## 他アプリからの利用

パッケージを実行機へ入れたうえで、配布フォルダをルートにする。

```python
from whisper_diarization_suite import (
    PipelineConfig,
    create_pipeline,
    transcribe_file,
    validate_embed_bundle,
)

cfg = PipelineConfig.windows_iris_xe()
# 任意: 起動前に欠落を列挙
# print(validate_embed_bundle(cfg))

result = transcribe_file("audio.wav", cfg)
# または
# 何本も処理するときは使い回し、終わったら with でモデルを解放する
with create_pipeline(cfg) as pipeline:  # 同梱モデルを検証してから作る
    result = pipeline.transcribe_file("audio.wav")
```

- `create_pipeline` / `transcribe_file` / `transcribe_pcm` は
  同梱欠落なら `ModelNotReadyError`。
- 環境変数: パッケージを読み込むと `OPENVINO_DISABLE_TELEMETRY=1` を設定する
  （既に値があれば変えない。OpenVINO の利用状況の送信を止めるため）。CT2 の
  フォールバックを使うときは `OMP_NUM_THREADS` と `MKL_NUM_THREADS` も同じく
  既定値だけ設定する（Windows のみ）。
  それ以外は書き換えない。
- マイクなど実時間の入力（`LiveTranscriber` / `StreamingSession`）、起動時の待機
  （`start_warmup()` / `ready`）、異常終了からの復旧（`journal.recover_segments`）、
  警告の受け取り（`on_diagnostic`）は配布フォルダの `EMBED_USAGE.md` を参照。
- 実行機に書くのは、ユーザーごとのコンパイルキャッシュ（`%LOCALAPPDATA%` の下）、
  退避の一時ファイル（一時フォルダ。終了時に消える）、指定した録音とジャーナルだけ。
- 第三者のモデルのライセンスは `THIRD_PARTY_NOTICES.md`（話者分離は CC BY 4.0）。
- 診断は `describe_bundle()`。

## 組み立て

開発機で IR / ONNX を用意したうえで:

```bash
python scripts/pack_embed.py -o dist/wds-embed
```

IR または ONNX が無いと終了コード 1。`--model-dir` /
`--diarization-dir` でパスを上書きできる。

### Python ごと同梱する（実行機に Python が無いとき）

開発機（Windows、Python 3.12、ネットワークあり）で
`python scripts/build_dist.py --zip` を実行すると、モデルを確かめてから
次の 1〜3 をまとめて行う（`--check` で確かめるだけ）。

1. `python scripts/fetch_wheels.py -o wheelhouse` で依存の wheel を集める
   （win_amd64・cp312。sdist しか無い unidic-lite はここで wheel にする）。
2. python.org から `python-3.12.x-embed-amd64.zip` を落とす。
3. `python scripts/pack_embed.py -o dist/wds-embed --python-embed python-3.12.10-embed-amd64.zip --wheelhouse wheelhouse`

`python/` に展開し、`python312._pth` を `Lib\site-packages` と `import site` が
効く形に書き換え、このパッケージ（リポジトリから wheel を作る）と依存を
`wheelhouse` だけから入れる（`--no-index`）。VC++ ランタイムは System32 から写す
（`--vc-runtime` で取り出し元を変えられる。`msvcp140.dll` が無ければ失敗）。
入れた配布物の名前と版は `wds_manifest.json` の `python_runtime` に残る。

組み立てたら、**Python も VC++ 再頒布可能パッケージも入っていない Windows**
（Windows サンドボックスなど）で `wds-bench.cmd` を起動して確かめる。

Iris Xe 上で短い音声を 1 回通し、できた `ov_cache` だけを後から同梱する
（`--include-ov-cache`。UHD で作ったキャッシュは使わない）。

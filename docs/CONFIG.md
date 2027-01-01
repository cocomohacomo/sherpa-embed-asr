# 設定（Python と C++ で 1 つのスキーマ、既定値も 1 か所）

エンジンの設定は `python/sherpa_embed_asr/config_schema.json` に一度だけ書く。**既定値もここにだけ書く**。
Python のハーネス（`AsrHarnessConfig.from_json` / `from_dict`）も C++ エンジン（`config=<json>`）も、
このスキーマで `configs/*.json` を読み、同じ既定から始めるので、同じファイルなら同じ設定で動く。

| 項目 | 意味 |
|------|------|
| `key` | 共通の名前（Python `AsrHarnessConfig` のフィールド名） |
| `json` | `configs/*.json` での場所（先に見つかったものを使う。例 `["enable_diarization", "diarization.enabled"]`） |
| `native` | C++ のオプション名（旧名）。無ければ C++ 未対応 |
| `struct` | C の `AsrConfig` のフィールド（モデルのパス・スレッド数など） |
| `default` | 製品の既定値 |
| `python: false` | C++ にだけある項目（Python の部品が使うものもある） |

## 既定値の読み方
| 読む側 | 読み方 |
|---|---|
| Python `AsrHarnessConfig` | `@schema_defaults` がスキーマの既定を入れる（クラスに値を書くとエラー） |
| Python 部品 `DiarizationConfig` / `TurnOptions` | `config_schema.default("キー")` |
| C++ エンジン（オプション・`asr_config_init_defaults`・モデルのファイル名） | ビルド時に埋め込んだスキーマ（`SchemaDefaultOptions()` / `SchemaDefault()`） |
| C++ 部品 `DiarizationOptions` / `TurnOptionsNative` | `SchemaFloat("名前")` など |
| `configs/*.json` | **既定と違う値だけ**を書く（`asr_diarization.json` は話者分離 ON と `soft_cap` など） |

話者分離などの部品を直接使っても製品と同じ既定で動く（以前は、切る位置が部品では `quietest`・製品では `pause_only`、
類似度の閾値が Python の部品だけ 0.35 など、食い違っていた）。部品の内部だけの調整値（スキーマに無いもの）は部品側に書く。

## 使い方
- Python: `AsrHarnessConfig.from_json("configs/asr_diarization.json")`
- C / C++: `asr_engine_create_ex(&cfg, "config=configs/asr_diarization.json;vad_threshold=0.4")`
  - 設定ファイルの値は `AsrConfig` の値より優先、オプション文字列はさらに優先。
  - オプション名は共通の名前（`vad_min_silence_duration`）でも旧名（`vad_min_silence`）でもよい。
  - モデルのファイル名だけ（`encoder-epoch-99-avg-1.int8.onnx`）は `asr.model_dir`（省略時は既定の場所）の下として扱う（Python と同じ）。
- C#: `new AsrEngineOptions { ConfigPath = "configs/asr_diarization.json" }`
- 確認: `asr_options_dump(cfg, options, buf, len)` が C++ の解釈結果を JSON で返す。

## 既定値を変えるとき
1. `config_schema.json` の `default` を直す。
2. `python -m sherpa_embed_asr.config_schema` の出力で下の「設定の一覧」を置き換える。
3. `cmake --build build` のあと `python -m pytest python/tests/test_config_parity.py`。

## 設定を追加するとき
1. `config_schema.json` に 1 行足す（`json` の場所、`default`、C++ でも使うなら `native`）。
2. `AsrHarnessConfig` に型だけのフィールドを足す（既定値は書かない）。
3. C++ でも使うなら `EngineOptionsNative`（src/engine_options.hpp）・`ParseOptions`・`DumpOptions`（src/engine_options.cpp）に足す（既定値は書かない）。
4. 下の一覧を作り直す。

`python/tests/test_config_parity.py` が、スキーマの抜け・C++ だけのオプション・設定ファイルごとの値・
Python / C++ / 部品の既定の食い違い・設定ファイルが既定を書き直していないこと・この一覧が最新であることを検出する。

## C++ が対応していない項目
`llm_context_reading`（かな読みはホスト側で付ける。C++ は `reading: null` を出し、
NativeStreamingAsr / C# ホストが埋める）。
Phase 20 の評価専用ノブ（schema の `"eval": true`。native は無視）:
`diarization.frame_refine` / `pause_split_sec` / `seg_change_split` /
`seg_change_min_sec` / `embedder`。
ホストのクラスタ既定は sherpa-onnx の CAM++（`embedder=ort` は製品では無視）。
既定の `diarization.embed_backend=trunk` が sherpa 同梱 ORT + knf fbank の共有トランクを使う
（split ONNX が無いときは host CAM++ にフォールバック）。
`diarization.backend=native` が C++ の声紋識別（未設定時は今と同じ匿名 `spk_N`）。
`backend=oed` は互換エイリアス（Python 参照ファクトリも同じ値で選ぶ）。
テストの `PYTHON_ONLY` / `EVAL_ONLY` で管理。
`parallel_workers` は C++ でも Python と同じ意味: 1 = 呼び出し側スレッドで確定、2 以上 = その数の ASR スレッドが
待ち行列の発話を先に認識し、確定用ワーカー 1 本が順序どおりに話者付けと出力をする（0 = 自動、コア数 − 1、最大 4）。
`asr_pool_threads` はそのときの認識器の ORT スレッド数。既定 0 = 自動: 途中経過あり（`emit_partials`）ならコア数 / 2
（4 コアで途中経過 77 ms = プール導入前と同等、e2e RTF 0.031）、途中経過なし（ファイル処理）ならコア数 / ワーカー数
（既定、e2e RTF 0.025）。作るときの設定で決まるので、途中で `emit_partials=1` にするなら最初から 1 で作る。いずれも 1〜`num_threads_asr`。1 以上を書くとその値（docs/REFACTOR_REPORT.md B1）。

## 設定の一覧
`—` はその言語に無い設定。真偽は `true` / `false`、`null` は無効（例: 短文フィルタ off）。

| 設定ファイル（configs/*.json） | Python（AsrHarnessConfig） | C++（options / AsrConfig） | 既定 |
|---|---|---|---|
| `asr.model_dir` | model_dir | AsrConfig.model_dir | `models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01` |
| `vad.model` | vad_model_path | AsrConfig.vad_model_path | `models/silero_vad.int8.onnx` |
| `vad.threshold` | vad_threshold | vad_threshold | `0.25` |
| `vad.threshold_diarization` | vad_threshold_diarization | vad_threshold_diarization | `0.35` |
| `vad.min_silence_duration` | vad_min_silence_duration | vad_min_silence | `0.5` |
| `vad.min_speech_duration` | vad_min_speech_duration | vad_min_speech | `0.1` |
| `vad.speech_pad_sec` | vad_speech_pad_sec | speech_pad_sec | `0.35` |
| `asr.encoder` | encoder | AsrConfig.encoder_path | `encoder-epoch-99-avg-1.int8.onnx` |
| `asr.decoder` | decoder | AsrConfig.decoder_path | `decoder-epoch-99-avg-1.onnx` |
| `asr.joiner` | joiner | AsrConfig.joiner_path | `joiner-epoch-99-avg-1.int8.onnx` |
| `asr.tokens` | tokens | AsrConfig.tokens_path | `tokens.txt` |
| `provider` | provider | AsrConfig.provider | `cpu` |
| `sample_rate` | sample_rate | AsrConfig.sample_rate | `16000` |
| `num_threads_asr` | num_threads_asr | AsrConfig.num_threads_asr | `2` |
| `max_speech_sec` | max_speech_sec | AsrConfig.max_speech_sec | `20.0` |
| `rtf_warn_threshold` | rtf_warn_threshold | AsrConfig.rtf_warn_threshold | `1.2` |
| `enable_diarization` / `diarization.enabled` | enable_diarization | AsrConfig.enable_diarization | `false` |
| `max_speakers` / `diarization.max_speakers` | max_speakers | AsrConfig.max_speakers | `0` |
| `diarization.deferred` | — | diarization_deferred | `false` |
| `diarization.deferred_margin` | — | diarization_deferred_margin | `0.05` |
| `diarization.deferred_far` | — | diarization_deferred_far | `0.15` |
| `diarization.soft_cap` | diarization_soft_cap | soft_cap | `32` |
| `diarization.similarity_threshold` | diarization_similarity | similarity_threshold | `0.45` |
| `diarization.sticky_similarity` | diarization_sticky_similarity | sticky_similarity | `0.3` |
| `diarization.speaker_memory` | diarization_speaker_memory | speaker_memory | `50` |
| `diarization.speaker_gap_seconds` | diarization_gap_seconds | speaker_gap_seconds | `2.5` |
| `diarization.sticky_max_sec` | diarization_sticky_max_sec | sticky_max_sec | `2.0` |
| `diarization.relabel_center` | diarization_relabel_center | relabel_center | `true` |
| `diarization.relabel_center_threshold` | diarization_relabel_center_threshold | relabel_center_threshold | `0.2` |
| `diarization.live_center` | diarization_live_center | live_center | `true` |
| `diarization.live_center_threshold` | diarization_live_center_threshold | live_center_threshold | `0.2` |
| `diarization.live_center_sticky` | diarization_live_center_sticky | live_center_sticky | `0.1` |
| `diarization.live_center_min_pieces` | diarization_live_center_min_pieces | live_center_min_pieces | `6` |
| `diarization.warmup_similarity` | diarization_warmup_similarity | warmup_similarity | `0.5` |
| `diarization.live_raw_join` | diarization_live_raw_join | live_raw_join | `0.7` |
| `diarization.relabel_raw_merge` | diarization_relabel_raw_merge | relabel_raw_merge | `0.8` |
| `diarization.relabel_new_similarity` | diarization_relabel_new_similarity | relabel_new_similarity | `0.5` |
| `diarization.relabel_threshold` | diarization_relabel_threshold | relabel_threshold | `0.55` |
| `diarization.relabel_consensus` | — | relabel_consensus | `false` |
| `diarization.relabel_micro_threshold` | diarization_relabel_micro_threshold | relabel_micro_threshold | `0.75` |
| `diarization.live_relabel_sec` | diarization_live_relabel_sec | live_relabel_sec | `30.0` |
| `diarization.min_new_speaker_sec` | diarization_min_new_speaker_sec | min_new_speaker_sec | `2.0` |
| `diarization.unsettled_similarity` | diarization_unsettled_similarity | unsettled_similarity | `0.35` |
| `diarization.expected_speakers` | diarization_expected_speakers | expected_speakers | `0` |
| `diarization.extra_speaker_min_sec` | diarization_extra_speaker_min_sec | extra_speaker_min_sec | `4.0` |
| `diarization.relabel_absorb_share` | diarization_relabel_absorb_share | relabel_absorb_share | `0.05` |
| `diarization.relabel_alike_share` | diarization_relabel_alike_share | relabel_alike_share | `0.12` |
| `diarization.relabel_alike_similarity` | diarization_relabel_alike_similarity | relabel_alike_similarity | `0.6` |
| `diarization.change_detection` | diarization_change_detection | change_detection | `true` |
| `diarization.change_threshold` | diarization_change_threshold | change_threshold | `0.35` |
| `diarization.change_window_sec` | diarization_change_window_sec | change_window_sec | `1.5` |
| `diarization.change_hop_sec` | diarization_change_hop_sec | change_hop_sec | `0.75` |
| `diarization.min_piece_sec` | diarization_min_piece_sec | min_piece_sec | `1.0` |
| `diarization.change_cut` | diarization_change_cut | change_cut | `pause_only` |
| `diarization.change_snap_pause_sec` | diarization_change_snap_pause_sec | change_snap_pause_sec | `0.1` |
| `diarization.change_snap_db` | diarization_change_snap_db | change_snap_db | `20.0` |
| `diarization.embed_cache` | diarization_embed_cache | embed_cache | `true` |
| `diarization.embed_cache_max` | diarization_embed_cache_max | embed_cache_max | `512` |
| `diarization.embed_backend` | diarization_embed_backend | embed_backend | `trunk` |
| `diarization.trunk_model` | diarization_trunk_model | trunk_model | `models/campplus_split/campplus_trunk.onnx` |
| `diarization.head_model` | diarization_head_model | head_model | `models/campplus_split/campplus_head.onnx` |
| `diarization.embed_trunk_share` | diarization_embed_trunk_share | embed_trunk_share | `true` |
| `diarization.share_edge_windows` | — | share_edge_windows | `true` |
| `diarization.asr_parallel` | diarization_asr_parallel | diar_asr_parallel | `true` |
| `turns.absorb_backchannel` | turn_absorb_backchannel | absorb_backchannel | `true` |
| `turns.backchannel_seconds` | turn_backchannel_seconds | backchannel_seconds | `1.0` |
| `diarization.embedding_model` | embedding_model | embedding_model | `models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx` |
| `diarization.segmentation_model` | segmentation_model | segmentation_model | `models/sherpa-onnx-pyannote-segmentation-3-0/model.onnx` |
| `diarization.seg_overlap` | diarization_seg_overlap | seg_overlap | `true` |
| `diarization.seg_aizuchi` | diarization_seg_aizuchi | seg_aizuchi | `true` |
| `diarization.seg_skip_no_change` | diarization_seg_skip_no_change | seg_skip_no_change | `true` |
| `diarization.frame_refine` | diarization_frame_refine | — | `false` |
| `diarization.pause_split_sec` | diarization_pause_split_sec | — | `0.3` |
| `diarization.seg_change_split` | diarization_seg_change_split | — | `false` |
| `diarization.seg_change_min_sec` | diarization_seg_change_min_sec | — | `1.0` |
| `diarization.embedder` | diarization_embedder | — | `host` |
| `diarization.backend` | diarization_backend | diarization_backend | `host` |
| `voiceprint.bundle` | voiceprint_bundle | voiceprint_bundle | `""` |
| `voiceprint.store` | voiceprint_store | voiceprint_store | `""` |
| `voiceprint.calibration` | voiceprint_calibration | voiceprint_calibration | `""` |
| `voiceprint.policy` | voiceprint_policy | voiceprint_policy | `strict` |
| `voiceprint.pin_identified` | voiceprint_pin_identified | voiceprint_pin_identified | `true` |
| `voiceprint.link_unverified` | voiceprint_link_unverified | voiceprint_link_unverified | `true` |
| `voiceprint.link_floor` | — | voiceprint_link_floor | `0.0` |
| `voiceprint.promote_min_sec` | voiceprint_promote_min_sec | voiceprint_promote_min_sec | `4.0` |
| `voiceprint.promote_every_sec` | voiceprint_promote_every_sec | voiceprint_promote_every_sec | `5.0` |
| `voiceprint.closed_set` | — | voiceprint_closed_set | `false` |
| `voiceprint.closed_floor` | — | voiceprint_closed_floor | `0.0` |
| `voiceprint.closed_margin` | — | voiceprint_closed_margin | `0.05` |
| `voiceprint.closed_center` | — | voiceprint_closed_center | `true` |
| `voiceprint.create_store` | voiceprint_create_store | voiceprint_create_store | `true` |
| `voiceprint.encrypt` | — | voiceprint_encrypt | `true` |
| `voiceprint.key_file` | — | voiceprint_key_file | `""` |
| `storage.user_dir` | — | user_dir | `""` |
| `storage.session_audio` | — | session_audio | `false` |
| `storage.session_audio_max_hours` | — | session_audio_max_hours | `12.0` |
| `polish_level` | polish_level | AsrConfig.polish_level | `off` |
| `emit_partials` | emit_partials | emit_partials | `false` |
| `early_commit_sec` | early_commit_sec | early_commit_sec | `8.0` |
| `early_commit_guard_sec` | early_commit_guard_sec | early_commit_guard_sec | `1.0` |
| `early_commit_quiet_db` | early_commit_quiet_db | early_commit_quiet_db | `35.0` |
| `early_commit_quiet_rel` | early_commit_quiet_rel | early_commit_quiet_rel | `0.5` |
| `numerals` | numerals | numerals | `digits` |
| `punct_cut_end_threshold` | punct_cut_end_threshold | punct_cut_end_threshold | `-4.0` |
| `punct_tidy` | — | punct_tidy | `true` |
| `punct_tidy_threshold` | — | punct_tidy_threshold | `-6.0` |
| `early_commit_force_factor` | early_commit_force_factor | early_commit_force_factor | `1.5` |
| `partial_interval_sec` | partial_interval_sec | partial_interval_sec | `0.2` |
| `partial_clock` | partial_clock | partial_clock | `wall` |
| `partial_growth` | partial_growth | partial_growth | `0.0` |
| `partial_max_duty` | partial_max_duty | partial_max_duty | `0.3` |
| `short_text_min_logprob` | short_text_min_logprob | short_text_min_logprob | `-0.35` |
| `short_text_max_chars` | short_text_max_chars | short_text_max_chars | `3` |
| `asr_lead_pad_sec` | asr_lead_pad_sec | asr_lead_pad_sec | `0.3` |
| `asr_redecode_min_cps` | — | asr_redecode_min_cps | `0.0` |
| `asr_redecode_gap_sec` | — | asr_redecode_gap_sec | `1.2` |
| `asr_redecode_empty` | — | asr_redecode_empty | `false` |
| `asr_hole_sec` | — | asr_hole_sec | `0.35` |
| `asr_speaker_split_sec` | — | asr_speaker_split_sec | `0.0` |
| `vad.rescue_db` | — | vad_rescue_db | `-45.0` |
| `vad.rescue_sec` | — | vad_rescue_sec | `0.3` |
| `vad.rescue_snr_db` | — | vad_rescue_snr_db | `12.0` |
| `vad.rescue_threshold` | — | vad_rescue_threshold | `0.1` |
| `audit_log` | — | audit_log | `""` |
| `asr_cut_lead_sec` | — | asr_cut_lead_sec | `1.0` |
| `language` | — | language | `ja` |
| `asr_languages` | — | asr_languages | `""` |
| `language_route_logprob` | — | language_route_logprob | `-0.2` |
| `language_route_margin` | — | language_route_margin | `0.08` |
| `language_route_min_logprob` | — | language_route_min_logprob | `-0.2` |
| `language_route_min_sec` | — | language_route_min_sec | `2.0` |
| `asr_head_gap_sec` | — | asr_head_gap_sec | `1.2` |
| `asr_tail_pad_sec` | asr_tail_pad_sec | asr_tail_pad_sec | `0.0` |
| `turn_commit` | turn_commit | turn_commit | `true` |
| `turn_commit_window_sec` | turn_commit_window_sec | turn_commit_window_sec | `1.5` |
| `turn_commit_threshold` | turn_commit_threshold | turn_commit_threshold | `0.35` |
| `turn_commit_pause_sec` | turn_commit_pause_sec | turn_commit_pause_sec | `0.15` |
| `turn_commit_guard_sec` | turn_commit_guard_sec | turn_commit_guard_sec | `0.25` |
| `turn_commit_interval_sec` | turn_commit_interval_sec | turn_commit_interval_sec | `0.5` |
| `asr_unit` | asr_unit | asr_unit | `segment` |
| `relabel_on_flush` | relabel_on_flush | relabel_on_flush | `true` |
| `relabel_changed_only` | — | relabel_changed_only | `false` |
| `continuous_time` | — | continuous_time | `true` |
| `asr_split_shift_sec` | asr_split_shift_sec | asr_split_shift_sec | `0.0` |
| `sentence_commit` | sentence_commit | sentence_commit | `false` |
| `sentence_commit_min_sec` | sentence_commit_min_sec | sentence_commit_min_sec | `2.0` |
| `sentence_commit_gap_sec` | sentence_commit_gap_sec | sentence_commit_gap_sec | `0.4` |
| `sentence_commit_guard_sec` | sentence_commit_guard_sec | sentence_commit_guard_sec | `0.6` |
| `sentence_commit_logodds` | sentence_commit_logodds | sentence_commit_logodds | `2.0` |
| `sentence_commit_min_evidence` | sentence_commit_min_evidence | sentence_commit_min_evidence | `30` |
| `parallel_workers` | parallel_workers | parallel_workers | `3` |
| `asr_pool_threads` | asr_pool_threads | asr_pool_threads | `0` |
| `punctuation` | punctuation | punctuation | `model` |
| `punct_model_path` | punct_model_path | punct_model | `configs/punct_ja_conv.bin` |
| `punct_nn_model_path` | punct_nn_model_path | punct_nn_model | `configs/punct_ja_gru.bin` |
| `dictionary_path` | dictionary_path | dictionary | `""` |
| `hotwords_score` | hotwords_score | hotwords_score | `4.0` |
| `hotwords.learned` | — | learned_hotwords | `adaptive` |
| `hotwords.learned_min` | — | learned_hotword_min | `1.0` |
| `hotwords.learned_max` | — | learned_hotword_max | `2.5` |
| `max_active_paths` | max_active_paths | max_active_paths | `8` |
| `asr.beam_search` | asr_beam_search | asr_beam_search | `true` |
| `asr.native_decode` | — | asr_native_decode | `true` |
| `asr.length_norm` | — | asr_length_norm | `0.0` |
| `asr.blank_penalty` | — | asr_blank_penalty | `0.3` |
| `debug` | debug | AsrConfig.debug | `false` |
| `llm.context` | llm_context | llm_context | `false` |
| `llm.low_logprob` | llm_context_low_logprob | llm_low_logprob | `-0.5` |
| `correction.suggest` | — | correction_suggest | `true` |
| `correction.model` | — | correction_model | `""` |
| `correction.auto_prob` | — | correction_auto_prob | `0.9` |
| `correction.suggest_prob` | — | correction_suggest_prob | `0.1` |
| `correction.lm_min_logprob` | — | correction_lm_min_logprob | `-0.05` |
| `correction.hotword_score` | — | correction_hotword_score | `2.0` |
| `correction.share_asr` | — | correction_share_asr | `true` |
| `correction.session_terms` | — | correction_session_terms | `50` |
| `seibunka.enabled` | — | seibunka | `true` |
| `postprocess.on_final` | — | final_postprocess | `true` |
| `seibunka.window` | — | seibunka_window | `3` |
| `seibunka.margin` | — | seibunka_margin | `1.0` |
| `seibunka.fillers` | — | seibunka_fillers | `true` |
| `seibunka.dict` | — | seibunka_dict | `models/seibunka/kana_kanji.tsv` |
| `seibunka.lm` | — | seibunka_lm | `configs/seibunka_ngram.bin` |
| `seibunka.keep` | — | seibunka_keep | `configs/seibunka_keep.tsv` |
| `seibunka.ranker` | — | seibunka_ranker | `configs/seibunka_ranker.bin` |
| `seibunka.ranker_weight` | — | seibunka_ranker_weight | `0.7` |
| `seibunka.single_margin` | — | seibunka_single_margin | `5.0` |
| `homophone.choices` | — | homophone_choices | `true` |
| `homophone.confirm_prob` | — | homophone_confirm_prob | `0.99` |
| `homophone.auto_prob` | — | homophone_auto_prob | `0.9` |
| `homophone.keep_evidence` | — | homophone_keep_evidence | `true` |
| `homophone.user_bonus` | — | homophone_user_bonus | `3.0` |
| `text.queue_max` | — | text_queue_max | `64` |
| `text.flush_timeout_sec` | — | flush_text_timeout_sec | `30.0` |
| `audio.conditioning` | — | audio_conditioning | `true` |
| `audio.hpf_hz` | — | audio_hpf_hz | `0.0` |
| `audio.gain` | — | audio_gain | `true` |
| `audio.max_gain_db` | — | audio_max_gain_db | `20.0` |
| `audio.gain_scope` | — | audio_gain_scope | `vad` |
| `audio.vad_hpf_hz` | — | audio_vad_hpf_hz | `0.0` |
| `audio.asr_filter` | — | audio_asr_filter | `false` |
| `input.sample_rate` | — | input_sample_rate | `0` |
| `input.mode` | — | input_mode | `mix` |
| `input.channel_gate_db` | — | channel_gate_db | `6.0` |
| `input.channel_hold_sec` | — | channel_hold_sec | `0.15` |
| `input.channel_min_share` | — | channel_min_share | `0.2` |
| `input.channel_xtc` | — | channel_xtc | `true` |
| `input.channel_diarization` | — | channel_diarization | `true` |
| `input.channel_fixed_speakers` | — | channel_fixed_speakers | `0` |
| `input.auto_array` | — | input_auto_array | `false` |
| `input.channel_speakers` | — | channel_speakers | `""` |
| `audio.notch` | — | audio_notch | `false` |
| `correction.lm` | — | correction_lm | `ngram` |
| `correction.ngram_surprisal` | — | correction_ngram_surprisal | `11.0` |
| `correction.redecode_span` | — | correction_redecode_span | `false` |
| `correction.span_context` | — | correction_span_context | `1` |
| `correction.redecode_logprob` | — | correction_redecode_logprob | `-1.0` |
| `correction.term_min_count` | — | correction_term_min_count | `2` |
| `llm.reading` | llm_context_reading | — | `auto` |
| `diarization.pause_change_threshold` | — | pause_change_threshold | `0.0` |
| `diarization.relabel_min_cluster_sec` | — | relabel_min_cluster_sec | `15.0` |
| `diarization.trim_silence_db` | — | trim_silence_db | `30.0` |
| `turns.max_gap_seconds` | — | max_gap_seconds | `3.0` |
| `turns.max_turn_seconds` | — | max_turn_seconds | `60.0` |

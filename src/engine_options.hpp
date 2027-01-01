/**
 * @file engine_options.hpp
 * @brief Engine options (internal): the native option set, "k=v;..."
 *        parsing, config=<json> preparation and the option dump.
 *        Shared by engine.cpp and c_api.cpp; not installed.
 */
#ifndef SHERPA_EMBED_ASR_ENGINE_OPTIONS_HPP_
#define SHERPA_EMBED_ASR_ENGINE_OPTIONS_HPP_

#include <cstdint>
#include <map>
#include <string>

#include "sherpa_embed_asr/asr_c_api.h"
#include "sherpa_embed_asr/diarization.hpp"
#include "sherpa_embed_asr/turns.hpp"

namespace sherpa_embed_asr {

/* Engine options. Every value starts at the product default from
 * config_schema.json (constructor: SchemaDefaultOptions() through
 * ParseOptions), so no default is written here; the comments say what the
 * knob does. */
struct EngineOptionsNative {
  EngineOptionsNative();
  std::string embedding_model{};
  std::string segmentation_model{};
  double early_commit_quiet_db{};
  /* Noise-adaptive pause depth: min(quiet_db, rel * (p90 - p5)); 0 = fixed
   * dB only (python early_commit_quiet_rel, docs/EARLY_COMMIT_NOISE.md). */
  double early_commit_quiet_rel{};
  double early_commit_sec{};
  double early_commit_guard_sec{};
  float vad_threshold{};
  float vad_threshold_diarization{}; /* used instead when diarization is on (0 = vad_threshold) */
  float vad_min_silence{}; /* Phase 15 (was 0.25): fewer mid-sentence cuts */
  double early_commit_force_factor{};
  float vad_min_speech{};
  double speech_pad_sec{};
  /* Zeros prepended to every ASR input: the JA Zipformer drops the first
   * phrase of segments that start right at speech (python asr_lead_pad_sec,
   * docs/ASR_LEAD_PAD.md). Char times are shifted back. 0 = off. */
  double asr_lead_pad_sec{};
  /* Zeros appended to every ASR input: a segment cut right after speech can
   * lose most of its text without trailing frames (docs/CER_TARGET.md). */
  double asr_tail_pad_sec{};
  /* A final with fewer plain chars than this per second of audio (>= 1.5 s)
   * is decoded again with 0.3 s more trailing silence; 0 = off. */
  double asr_redecode_min_cps{};
  /* ... or with a stretch of at least this many seconds without a token
   * (a dropped phrase: the partial showed it, the final lost it); 0 = off.
   * Default 1.2 (docs/CER_TARGET.md). */
  double asr_redecode_gap_sec{1.2};
  /* ... or with nothing decoded from audio that has sound in it */
  bool asr_redecode_empty{false};
  /* silence in front of a final that starts at an early / sentence commit cut
   * (in speech, no pre-roll); 0 = asr_lead_pad_sec as for any final */
  double asr_cut_lead_sec{1.0};
  /* a stretch of at least this many seconds with sound and no token inside a
   * final is decoded alone and put in (RestoreHoles); 0 = off */
  double asr_hole_sec{0.35};
  /* a final is decoded per speaker: cut where segmentation-3.0 hears the
   * voice turn to another speaker, pieces at least this long (0 = off;
   * docs/COVERAGE.md) */
  double asr_speaker_split_sec{0.0};
  /* rescue: audio between two jobs with sound (at least this loud, dBFS, for
   * vad_rescue_sec) the VAD did not take is decoded as a job of its own;
   * 0 = off (docs/COVERAGE.md) */
  double vad_rescue_db{-45.0};
  double vad_rescue_sec{0.3};
  double vad_rescue_threshold{0.1}; /* gaps with sound: the VAD again at this threshold; 0 = off */
  double vad_rescue_snr_db{12.0}; /* ... and this much over the room's noise floor */
  /* JSONL of every segmentation and drop decision (docs/COVERAGE.md):
   * VAD segments, finalization jobs and why they were cut, decodes and what
   * was dropped and why. "" = off. */
  std::string audit_log{};
  /* A final whose first token comes this many seconds after its start, with
   * sound before it, is a dropped head: that part is decoded alone and put in
   * front (the decoder drops the first phrase of long segments). 0 = off. */
  /* language profiles (docs/MULTILINGUAL.md): the main model's language;
   * other languages as "en:models/dir,ko:models/dir" (a Zipformer each);
   * a final whose mean token log-prob is below language_route_logprob is
   * decoded by them too, the surest (by language_route_margin) wins */
  std::string language{"ja"};
  std::string asr_languages{};
  double language_route_logprob{-0.2};
  double language_route_margin{0.08};
  double language_route_min_logprob{-0.2}; /* the other language must be this sure itself */
  double language_route_min_sec{2.0};       /* shorter finals stay with the main model */
  double asr_head_gap_sec{1.2};
  int punctuation{}; /* 0 off, 1 rule, 2 model (falls back to rule) */
  std::string punct_model{}; /* Phase 18 (CC0 alt: punct_ja_cv.tsv) */
  std::string punct_nn_model{};   /* BiGRU of the punctuation ensemble ("" = off) */
  std::string root; /* install root ("" → discover) */
  /* Phase 16: suite-format term dictionary JSON; terms also bias the
   * decoder (hotwords → modified_beam_search) unless hotwords_score <= 0. */
  std::string dictionary;
  /* docs/DICTIONARY.md: 4.0 for >= 3-char terms (scaled by length), beam 8 */
  float hotwords_score{};
  int32_t max_active_paths{};
  /* the finals' recognizer: modified_beam_search from Init (true: live terms
   * apply on the next decode, no rebuild) or greedy_search (false: a beam
   * recognizer is built in the background when hotwords arrive) */
  bool asr_beam_search{true};
  /* greedy_search only: subtracted from the blank logit of every frame
   * (sherpa-onnx blank_penalty) — the decoder emits a character where it
   * would keep silent: fewer dropped phrases, the extra fillers go in 正文化
   * (docs/COVERAGE.md §12). 0 = off */
  double asr_blank_penalty{0.3};
  bool asr_native_decode{true}; /* transducer.hpp: the ASR model on onnxruntime directly; false = sherpa-onnx's recognizer */
  double asr_length_norm{0.0}; /* beam search, native decoder: the final choice is score / length^this. sherpa-onnx's 1 favours longer texts (docs/ASR_SEARCH.md) */
  bool emit_partials{};
  /* Phase 16: partial cadence + sentence-boundary commit (python
   * AsrHarnessConfig.partial_* / sentence_commit_*). */
  double partial_interval_sec{};
  bool partial_stream_clock{}; /* partial_clock=stream|wall */
  /* wall clock: partial decodes <= this share of wall time (python
   * partial_max_duty); 0 or >= 1 = fixed partial_interval_sec cadence */
  double partial_max_duty{};
  /* python partial_growth: > 0 = the next partial of the same open
   * utterance also waits until it is (1 + growth) x as long */
  double partial_growth{};
  /* LLM interface (python llm_context / llm_context_low_logprob): one
   * ASR_EVENT_LLM_CONTEXT JSON record after every final (output only;
   * docs/LLM_INTERFACE.md). The kana reading is the host's. */
  bool llm_context{};
  /* context correction (CorrectionRuntime, docs/LIGHT_CORRECTION.md): the
   * character n-gram flags spans, ASR re-decodes with the session terms as
   * hotwords, a choice decides — ASR_EVENT_CORRECTION, applied or suggested */
  bool correction_suggest{};
  std::string correction_model{};     /* retired (in-process LLM): naming it warns */
  double correction_auto_prob{};      /* P(variant) to apply it */
  double correction_suggest_prob{};   /* P(variant) to offer it */
  double correction_lm_min_logprob{}; /* flag: ASR log-prob at most this with the n-gram surprisal */
  float correction_hotword_score{};   /* boost of the dictionary / live terms in the re-decode */
  bool correction_share_asr{true};     /* re-decode on the engine's recognizer when it is beam search already */
  /* true: a FINAL's text is post-processed (punctuation, dictionary, numerals)
   * before it is emitted. false: the FINAL carries the text as the ASR decoded
   * it, at once, and all text post-processing (with 正文化) arrives in its
   * NORMALIZED event — the screen follows the ASR's own speed (docs/POSTPROCESS.md §7).
   * Needs the text worker (seibunka or correction on); else as true. */
  bool final_postprocess{true};
  int32_t correction_session_terms{}; /* session term pool fed back as hotwords; 0 = off */
  /* input conditioning before VAD + ASR (docs/AUDIO_CONDITIONING.md) */
  bool audio_conditioning{};
  double audio_hpf_hz{};
  bool audio_gain{};
  double audio_max_gain_db{};
  bool audio_notch{};
  std::string audio_gain_scope{};  /* "all" | "vad": the gain on the VAD feed only */
  double audio_vad_hpf_hz{};
  bool audio_asr_filter{};         /* split mode: false = ASR / diarization get the raw input */       /* extra high-pass on the VAD feed (split mode) */
  /* multichannel input (docs/MULTICHANNEL_PLAN.md): "mix" (sum to one
   * channel, today's path) | "separate" (one microphone per speaker) |
   * "auto" (decided on the first ~3 s of speech; unsure = mix). May change
   * between streams (SetRuntimeOptions, under audio_stats_mu) */
  int32_t input_sample_rate{0};    /* Hz of the pushed audio; 0 = AsrConfig.sample_rate */
  std::string input_mode{};
  double channel_gate_db{};    /* own voice: this far above the leak expected from the others */
  double channel_hold_sec{};   /* gate held open after the own voice */
  double channel_min_share{};  /* drop a final with less own voice than this */
  std::string channel_speakers{}; /* comma-separated speaker ids (default ch_0, ch_1, ...) */
  bool input_auto_array{false};   /* auto: two microphones of one device -> input_mode=array (AuxIVA) */
  bool channel_diarization{};    /* separate, diarization on: speakers by voice (0: the channel is the speaker) */
  /* ... but the first N channels keep their channel as the speaker: no voice work on them, and
   * their voices stay out of the others' speakers (channel 0 = the host's own microphone). May
   * change from the next stream on */
  int32_t channel_fixed_speakers{};
  bool channel_xtc{};            /* cross-talk cancellation before the gate (crosstalk.hpp) */
  /* "ngram" (the only scorer, docs/LIGHT_CORRECTION.md). "llm" / "lfm" (the
   * retired in-process LLM) run the n-gram with a correction_llm_retired warning */
  std::string correction_lm{};
  double correction_ngram_surprisal{}; /* light: flag on n-gram surprisal (nats per char) */
  int32_t correction_term_min_count{};  /* light: a session term recurred this often */
  /* light: hear only the doubted spans again, cut at word boundaries with
   * correction_span_context words of context each side (0 = the whole final) */
  bool correction_redecode_span{};
  int32_t correction_span_context{};
  double correction_redecode_logprob{}; /* light: re-decode when the ASR doubted a char this much */
  /* 正文化 (docs/SEIBUNKA.md): default on when the kana-kanji table exists */
  bool seibunka{};
  int32_t seibunka_window{};
  double seibunka_margin{};
  bool seibunka_fillers{};
  std::string seibunka_dict{};
  std::string seibunka_lm{};             /* character n-gram scorer ("" = configs/seibunka_ngram.bin) */
  std::string seibunka_keep{};           /* spellings kept in kana */
  std::string seibunka_ranker{};         /* BiGRU candidate ranker ("" = off) */
  double seibunka_ranker_weight{};
  double seibunka_single_margin{};       /* n-gram: margin for a one-kanji spelling */
  int32_t text_queue_max{};              /* text worker: finals keeping the correction stage */
  double flush_text_timeout_sec{};       /* Flush waits for the text worker this long (0 = not) */
  /* python parallel_workers: 1 = finals on the caller's thread (push_pcm
   * returns after them); anything else = one worker thread makes them in
   * stream order (push_pcm returns at once, partials skip while finals
   * wait). Above 1 (0 = auto) an ASR pool of that many threads decodes
   * queued utterances ahead of the ordered worker. */
  int32_t parallel_workers{};
  /* recognizer ORT threads with the pool (0 = num_threads_asr) */
  int32_t asr_pool_threads{};
  double llm_low_logprob{};
  /* python short_text_min_logprob / short_text_max_chars: drop an ASR result
   * of <= max chars whose mean token log-prob is below min (noise heard as
   * 「うん」). Needs ys_log_probs in the sherpa C API; >= 0 = off. */
  double short_text_min_logprob{};
  int32_t short_text_max_chars{};
  bool sentence_commit{}; /* no gain measured (docs/PHASE16) */
  bool turn_commit{};
  /* Phase 17: asr_unit=segment|piece, asr_split_shift_sec */
  /* asr_unit=piece (default): decode every speaker piece; segment = one
   * decode split by char time (late sentence-final stamps moved 「ます」 to
   * the next speaker; docs/SPEAKER_SPLIT_PUNCT.md). */
  bool segment_decode{};
  /* Overlap whole-utterance ASR with LabelSegment (python segment_future).
   * Only when asr_unit=segment; kill switch: diar_asr_parallel=false. */
  bool diar_asr_parallel{};
  bool numerals_digits{}; /* numerals=digits|kanji (python convert_numerals) */
  double punct_cut_end_threshold{};
  /* TidyMarks: a comma goes when the character n-gram finds the sentence
   * this much less likely with it (masked estimate); >= 0: n-gram check off */
  double punct_tidy_threshold{};
  /* symbols kept around the model + TidyMarks (docs/POSTPROCESS.md); off = the model's text as is */
  bool punct_tidy{};
  bool relabel_on_flush{};
  /* RELABEL events only for pieces whose speaker (or its name) is not what
   * the host was last told; false: every piece of the session each time */
  bool relabel_changed_only{};
  /* same-reading spellings the 正文化 stage is not sure of: pending choices
   * for the user, re-estimated after every pick (docs/HOMOPHONE.md) */
  bool homophone_choices{};
  double homophone_confirm_prob{};
  double homophone_auto_prob{};
  /* S2/S3 (docs/SPEAKER_HOTWORD_PLAN.md): shown speakers from the user's
   * answers only ("?" until sure); label_requests picks what to ask */
  bool diarization_deferred{false};
  double diarization_deferred_margin{0.05};
  double diarization_deferred_far{0.15};
  bool homophone_keep_evidence{true}; /* the user's picks outlive reset_diarization (a new meeting) */
  double homophone_user_bonus{};
  /* words learned from the user's edits (docs/SPEAKER_HOTWORD_PLAN.md §5):
   * adaptive = dictionary completion + masked n-gram estimate, strength in
   * [learned_hotword_min, learned_hotword_max]; fixed = the run of new
   * characters at hotwords_score (before 2026-11-13) */
  std::string learned_hotwords;
  float learned_hotword_min{};
  float learned_hotword_max{};
  /* REFACTOR B13: event and API times on the session axis — they go on
   * across reset / flush and restart at 0 only for the stream after
   * reset_diarization (a new meeting). false: every stream from 0 (the
   * Python reference; NativeStreamingAsr passes it). */
  bool continuous_time{};
  double asr_split_shift_sec{};
  double turn_commit_window_sec{};
  float turn_commit_threshold{};
  float turn_commit_pause_sec{};
  double turn_commit_guard_sec{};
  /* How often MaybeTurnCommit may run (was hard-coded 0.25 s). */
  double turn_commit_interval_sec{};
  double sentence_commit_min_sec{};
  double sentence_commit_gap_sec{};
  double sentence_commit_guard_sec{};
  double sentence_commit_logodds{};
  int32_t sentence_commit_min_evidence{};
  /* Diarization / turn knobs: component structs, also schema defaults. */
  DiarizationOptions dia;
  TurnOptionsNative turns;
  /* Voiceprint (native identification). backend=host keeps anonymous spk_N. */
  std::string diarization_backend{};
  std::string voiceprint_bundle{};
  std::string voiceprint_store{};
  std::string voiceprint_calibration{};
  std::string voiceprint_policy{};
  bool voiceprint_pin_identified{};
  bool voiceprint_link_unverified{};
  float voiceprint_link_floor{};    /* an unverified piece joins an enrolled voice only from this cosine; 0 = any */
  bool voiceprint_create_store{};
  bool voiceprint_encrypt{true};  /* docs/VOICEPRINT_ENCRYPTION.md */
  std::string voiceprint_key_file{};
  /* docs/STORAGE.md: the user data folder (relative user-data paths are
   * under it; "" = env / platform default) and the session audio recording */
  std::string user_dir{};
  bool session_audio{};
  double session_audio_max_hours{}; /* audio held at most this long (0: ~37 h, one WAV) */
  float voiceprint_promote_min_sec{};
  float voiceprint_promote_every_sec{};
  bool voiceprint_closed_set{};     /* all participants enrolled: closest enrolled speaker (docs/DIAR_VOICEPRINT_CLOSED.md) */
  float voiceprint_closed_floor{};
  float voiceprint_closed_margin{};
  bool voiceprint_closed_center{};
};

bool ParseBool(const std::string& v);
/** Strict, locale-independent number ("0.3x", "", "nan" → false). */
bool ParseNumber(const std::string& v, double* out);
/** asr_engine_set_options may change this native option at run time. */
bool IsRuntimeOption(const std::string& key);

/* key=value;key=value (also newline separated). Unknown keys → *unknown. */
void ParseOptions(const char* text, EngineOptionsNative* o, std::string* unknown);

/* Values that would size threads, buffers or integer conversions out of any
 * sane range: "" when fine, else what is wrong (Init then fails). */
std::string OptionRangeError(const EngineOptionsNative& o, const AsrConfig& c);

/* ---- config=<path.json>: shared schema (python AsrHarnessConfig.from_dict) ---- */
struct PreparedConfig {
  AsrConfig cfg{};
  std::map<std::string, std::string> owned; /* AsrConfig string fields */
  std::string options;                      /* json options first, then the caller's */
  std::string error;
};

/* Last value of `key` in an option string ("" when absent). */
std::string OptionValue(const std::string& opts, const std::string& key);
AsrPolishLevel PolishLevelFromText(const std::string& v);
/* Point AsrConfig string fields at `owned` (which must outlive *c). */
void ApplyOwnedStrings(const std::map<std::string, std::string>& owned, AsrConfig* c);
/* config=<json> in `options`: AsrConfig fields + native options from the
 * file, the caller's options after them (they override the file). */
bool PrepareConfig(const AsrConfig& in, const char* options, PreparedConfig* out);
/* Effective options by native name (asr_options_dump; parity tests). */
std::map<std::string, std::string> DumpOptions(const EngineOptionsNative& o, const AsrConfig& c);

}  // namespace sherpa_embed_asr

#endif  /* SHERPA_EMBED_ASR_ENGINE_OPTIONS_HPP_ */

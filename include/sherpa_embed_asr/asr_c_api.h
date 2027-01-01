/**
 * @file asr_c_api.h
 * @brief Stable C ABI for sherpa-embed-asr (Phase 1 MVP).
 *
 * Product embedding surface for Windows DX / C#. Python is measurement-only.
 */
#ifndef SHERPA_EMBED_ASR_ASR_C_API_H_
#define SHERPA_EMBED_ASR_ASR_C_API_H_

#include <stddef.h>
#include <stdint.h>

/* The version of this header (asr_version() returns the library's). */
#define ASR_VERSION_MAJOR 0
#define ASR_VERSION_MINOR 20
#define ASR_VERSION_PATCH 0
#define ASR_VERSION_STRING "0.20.0"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) || defined(__CYGWIN__)
#  ifdef SHERPA_EMBED_ASR_BUILD
#    define ASR_API __declspec(dllexport)
#  else
#    define ASR_API __declspec(dllimport)
#  endif
#else
#  define ASR_API __attribute__((visibility("default")))
#endif

/** Library semantic version string, e.g. "0.1.0-mvp". */
ASR_API const char* asr_version(void);

typedef enum AsrEventType {
  ASR_EVENT_PARTIAL = 1,
  ASR_EVENT_FINAL = 2,
  ASR_EVENT_SPEAKER = 3,   /* anonymous spk_N (unbounded online) */
  ASR_EVENT_POLISHED = 4,  /* Reserved. In-process polish is retired; hosts use
                              LLM-Context (ASR_EVENT_LLM_CONTEXT). Number kept
                              for ABI stability; the engine no longer emits it. */
  ASR_EVENT_METRICS = 5,
  ASR_EVENT_ERROR = 6,
  ASR_EVENT_TURN = 7,      /* suite TurnEvent: opened|updated|closed */
  ASR_EVENT_OVERLAP = 8,   /* second simultaneous voice (Phase 12/14):
                              spk_id = partner (may be NULL/""),
                              other_spk_id = primary, t0/t1 = range */
  ASR_EVENT_RELABEL = 9,   /* Phase 17 session re-labeling, one event per
                              labeled piece: t0/t1 = piece on the event
                              time axis (continuous_time=0: on the current
                              stream's clock, pieces of earlier streams
                              negative; t0_unix is absolute),
                              spk_id = corrected
                              id, other_spk_id = live id, turn_index = piece
                              index, speaker_count = pieces in this batch,
                              text = "live" (periodic, Phase 19) or "final".
                              Every piece of the session each time; option
                              relabel_changed_only=1: only those whose
                              speaker or name changed since last sent (the
                              index and count are then of the pieces sent;
                              none changed = no event) */
  ASR_EVENT_LLM_CONTEXT = 10, /* option llm_context=1: right after each final,
                              text = llm_context JSON record (schema
                              sherpa-embed-asr.llm-context/2, docs/
                              LLM_INTERFACE.md; "reading" is null, a host
                              adds the kana reading). Output only. */
  ASR_EVENT_CORRECTION = 11 /* option correction_suggest=1: context correction
                              of a final from the text worker (character
                              n-gram + re-decode, choice not generation). text = new
                              text, raw_text = the final's text, turn_index =
                              correction id, t0_unix / t1_unix = the final;
                              correction_applied says whether the library
                              decided it or offers it to the user.
                              docs/LIGHT_CORRECTION.md */,
  ASR_EVENT_NORMALIZED = 12 /* 正文化 of a final (option seibunka, default on
                              when its model and table exist; docs/SEIBUNKA.md):
                              text = the written-style text, raw_text = the
                              final (after an applied correction), t0_unix /
                              t1_unix = the final, correction_options = JSON
                              {"applied":[{"from","to","gain"}],
                              "suggestions":[...]} — suggestions are rarer
                              spellings left for the user. Only listed fillers
                              are removed; no word is added, reordered or
                              paraphrased. Transcript exports use this text. */
} AsrEventType;

/*
 * Retired (0.20.0): the levels are kept for ABI stability; the engine accepts a
 * polish_level and ignores it (init warning "polish_retired"). An external LLM
 * reads llm_context instead (docs/LLM_INTERFACE.md).
 */
typedef enum AsrPolishLevel {
  ASR_POLISH_OFF = 0,
  ASR_POLISH_KEBA = 1,      /* ケバ取り */
  ASR_POLISH_FILLER = 2,    /* フィラー除去 */
  ASR_POLISH_NORMALIZE = 3, /* 正文化 */
  ASR_POLISH_SUMMARIZE = 4, /* 要約（窓） */
  ASR_POLISH_CLEAN = 5,     /* keba → filler (python polish_level "clean") */
  ASR_POLISH_FORMAL = 6,    /* keba → filler → normalize ("formal") */
  /* Legacy aliases (same numeric values as keba/filler/normalize). */
  ASR_POLISH_A = 1,
  ASR_POLISH_B = 2,
  ASR_POLISH_C = 3
} AsrPolishLevel;

/**
 * Engine configuration. Paths are UTF-8. Zero/empty fields use defaults.
 * provider default: "cpu" (the only product path). Other values,
 * including "openvino:<cfg>", fail init. The fields stay so the
 * struct layout does not move.
 */
typedef struct AsrConfig {
  const char* model_dir;          /* JA Zipformer directory */
  const char* vad_model_path;     /* silero_vad.int8.onnx */
  const char* tokens_path;        /* optional override; else model_dir/tokens.txt */
  const char* encoder_path;       /* optional; else INT8 under model_dir */
  const char* decoder_path;
  const char* joiner_path;
  const char* provider;           /* "cpu" (only product value) */
  const char* openvino_config;    /* ignored; kept for struct layout */
  int32_t sample_rate;            /* Hz of the audio the host pushes, default 16000 (see asr_engine_push_pcm) */
  int32_t num_threads_asr;        /* 1..2 recommended */
  int32_t enable_diarization;     /* embedding diarizer (see create_ex) */
  int32_t max_speakers;           /* 0 = unbounded soft-cap later */
  AsrPolishLevel polish_level;    /* retired: anything but off warns polish_retired */
  float max_speech_sec;           /* VAD max speech, default 20 */
  float rtf_warn_threshold;       /* default 1.2 */
  int32_t debug;
} AsrConfig;

typedef struct AsrEvent {
  AsrEventType type;
  const char* text;       /* partial/final/polished/error; turn kind */
  const char* spk_id;     /* "spk_N" when diarization on */
  double t0_sec;
  double t1_sec;
  double rtf;             /* metrics / last segment */
  double audio_sec;
  double wall_sec;
  int64_t rss_bytes;      /* best-effort; 0 if unknown */
  const char* provider_used;
  int32_t fell_back_to_cpu;
  int32_t turn_index;     /* ASR_EVENT_TURN index; else -1 */
  int32_t speaker_count;  /* live prototype count when diarization on */
  /* ---- Phase 14 (appended; older readers ignore) -------------------- */
  double speech_t0_sec;   /* FINAL/SPEAKER/TURN: unpadded speech span */
  double speech_t1_sec;
  int32_t overlapped;     /* FINAL/SPEAKER/TURN: another voice overlapped */
  int32_t backchannel;    /* FINAL/SPEAKER/TURN: aizuchi */
  const char* raw_text;   /* FINAL: text before punctuation / dictionary */
  const char* other_spk_id; /* OVERLAP: primary speaker */
  /* ---- Phase 19 (appended; older readers ignore) -------------------- */
  const double* char_times; /* FINAL: absolute start time (s) of each code
                               point of raw_text that is not punctuation or
                               whitespace; NULL / 0 when unavailable. Valid
                               only during the callback. */
  int32_t char_count;
  /* ---- Voiceprint (appended; older readers ignore). NULL / 0 when the
   *  engine has no identification overlay (backend=host or unset). Credit
   *  a user-facing name only when speaker_status is "identified". -------- */
  const char* speaker_status;     /* identified | unknown | unidentifiable */
  const char* speaker_assignment; /* user | voiceprint | cluster | promotion */
  const char* speaker_name;       /* display name */
  double speaker_confidence;
  const char* speaker_candidates; /* JSON array of {speaker,llr,posterior} */
  /* ---- Unique timestamps (appended; older readers ignore) ------------
   *  Event times (t0_sec, speech_t0_sec, char_times, …) are on the session
   *  axis: they go on across reset / flush, and the stream after
   *  asr_engine_reset_diarization (a new meeting) starts at 0 again. The
   *  times the host passes back (label_speaker, move_segment, edit_final …)
   *  are on the same axis. Option continuous_time=0: every stream from 0
   *  (the editing APIs then name pieces of the current stream only).
   *  stats_json stream_offset_sec = where the current stream starts.
   *  t0_unix / t1_unix are seconds since 1970 (system clock): the session
   *  starts at the wall-clock time of its first sample and every later
   *  stream at max(elapsed wall clock, end of the previous stream), so they
   *  never overlap or go back. 0 when unknown (metrics, errors). */
  double t0_unix;
  double t1_unix;
  /* ---- Context correction (appended; older readers ignore) -----------
   *  ASR_EVENT_CORRECTION (docs/LIGHT_CORRECTION.md): the final whose
   *  t0_unix / t1_unix match, raw_text = its text, text = the new text.
   *  correction_applied = 1: decided by the library (the audio was decoded
   *  again and the choice has P >= correction_auto_prob, or only commas
   *  were dropped) — replace the final; transcript exports already have it.
   *  0: a suggestion for the user to confirm; correction_options NULL =
   *     no alternative (nothing to pick), only 【】 around
   *  doubtful spans when no alternative was heard). */
  int32_t correction_applied;
  double correction_prob;
  const char* correction_options; /* JSON [{"text":..,"prob":..}] or NULL */
  /* ---- Multichannel input (appended; docs/MULTICHANNEL_PLAN.md) -------
   *  FINAL / SPEAKER / PARTIAL, and the final's for CORRECTION / NORMALIZED
   *  (finals of two channels may have the same times): the input channel
   *  (0 for single-channel input and input_mode=mix). */
  int32_t channel;
  /* ---- Language profiles (appended; docs/MULTILINGUAL.md) -------------
   *  FINAL: the language whose model decoded it (option `language` for the
   *  main model, else a language of asr_languages). */
  const char* language;
  /* ---- Input integrity (appended) --------------------------------------
   *  FINAL: seconds of this utterance's start the engine no longer held
   *  (normally 0): the text covers only the rest. Not a short utterance. */
  double lost_head_sec;
} AsrEvent;

/* Event callback. It runs on the thread that made the event (push_pcm's
 * caller, the finalization worker, or the text worker). Inside it, only
 * read-only calls are allowed: push_pcm, flush, relabel*, drain, reset*,
 * set_options, set_callback, transcript_clear, diarization_set_soft_cap, the
 * voiceprint edits and destroy return -1 (or do nothing) with last_error
 * "not allowed from inside the event callback". */
typedef void (*AsrEventCallback)(const AsrEvent* event, void* user_data);

typedef struct AsrEngine AsrEngine;

/* Why a call failed: asr_engine_last_error_code after a -1 return (the text
 * stays in asr_engine_last_error). Engine calls keep returning -1 (= ASR_ERR_FAILED);
 * calls without an engine (asr_file_seal / asr_file_unseal) return the code itself.
 * New codes may be added; treat an unknown negative value as ASR_ERR_FAILED. */
typedef enum AsrErrorCode {
  ASR_OK = 0,
  ASR_ERR_FAILED = -1,              /* any other failure (see the text) */
  ASR_ERR_INVALID_ARGUMENT = -2,    /* NULL / empty / out-of-range argument */
  ASR_ERR_NOT_READY = -3,           /* the engine has no models loaded */
  ASR_ERR_BUSY = -4,                /* not now: inside the event callback, or a stream is open */
  ASR_ERR_NOT_FOUND = -5,           /* the file (model, pack, session) is not there */
  ASR_ERR_IO = -6,                  /* a file cannot be read or written */
  ASR_ERR_FORMAT = -7,              /* not this kind of file, damaged, another version or speaker model */
  ASR_ERR_UNSUPPORTED = -8,         /* the feature is off in this engine (diarization, voiceprints, text stages) */
  ASR_ERR_CRYPTO_UNAVAILABLE = -9,  /* this build cannot encrypt / decrypt */
  ASR_ERR_PASSPHRASE_REQUIRED = -10,/* the file is sealed with a passphrase and none was given */
  ASR_ERR_ACCESS_DENIED = -11,      /* wrong passphrase, another user / machine, a missing key, or altered */
  ASR_ERR_INTERNAL = -12            /* an unexpected error inside the library */
} AsrErrorCode;
/* ASR_OK when the last call succeeded or left only a warning. */
ASR_API int32_t asr_engine_last_error_code(const AsrEngine* engine);
/* "ASR_ERR_FORMAT" ... ("ASR_ERR_UNKNOWN" for other values); static storage. */
ASR_API const char* asr_error_name(int32_t code);

/** Fill config with product defaults (CPU provider, JA, RTF warn 1.2). */
ASR_API void asr_config_init_defaults(AsrConfig* config);

/**
 * ~3.8 GB laptop profile: 1 ASR thread, diarization off.
 * Same JA Zipformer INT8 paths as defaults; prefer for low RSS hosts.
 */
ASR_API void asr_config_init_low_mem(AsrConfig* config);

ASR_API AsrEngine* asr_engine_create(const AsrConfig* config);

/**
 * Create with extra ``key=value`` options separated by ';' or newlines
 * (ABI-stable extension point; unknown keys are reported via last_error
 * but do not fail). Keys (defaults = Python reference):
 *   root                                     (install root; default: discover)
 *   embedding_model, segmentation_model      (paths; "" = off/fallback)
 *   early_commit_sec=8  early_commit_guard_sec=1  early_commit_quiet_db=35
 *   vad_threshold=0.25 vad_min_silence=0.5 vad_min_speech=0.1
 *   early_commit_force_factor=1.5  pause_change_threshold=0 (off)
 *   speech_pad_sec=0.35  punctuation=model|rule|off  punct_model=<tsv>
 *   similarity_threshold=0.34 sticky_similarity=0.3 change_threshold=0.35
 *   sticky_max_sec=2
 *   asr_unit=segment|piece  relabel_on_flush=1  relabel_threshold=0.55
 *   relabel_changed_only=0
 *   relabel_micro_threshold=0.75  relabel_min_cluster_sec=15
 *   warmup_similarity=0.44 live_raw_join=0.35 relabel_raw_merge=0.69 relabel_new_similarity=0.43
 *   live_relabel_sec=30 (0 = off)
 *   config=<configs/NAME.json>  (settings file via the shared schema; the other
 *   options override it; canonical python names are accepted too)
 *   dictionary=<terms .json/.csv/.tsv>  hotwords_score=4 (per-term score =
 *   boost, else score x length factor; 0 = no decoder biasing)
 *   max_active_paths=8  numerals=digits|kanji  punct_cut_end_threshold=-4
 *   early_commit_quiet_rel=0.5  asr_lead_pad_sec=0.3
 *   change_detection=1 seg_overlap=1 seg_aizuchi=1
 *   absorb_backchannel=1 backchannel_seconds=1 max_gap_seconds=3
 *   max_turn_seconds=60 emit_partials=1 (interim text; default 0)
 *   diarization_backend=host|native|oed  (oed = native alias; default host)
 *   voiceprint_bundle=<OEDBNDL1> voiceprint_store=<OEDSTOR2>
 *   voiceprint_policy=strict voiceprint_pin_identified=1
 *   voiceprint_link_unverified=1 voiceprint_link_floor=0.55 voiceprint_create_store=1
 */
ASR_API AsrEngine* asr_engine_create_ex(const AsrConfig* config,
                                        const char* options);

/* Version-safe forms (prefer these in C / C++ hosts): the host passes
 * sizeof(AsrConfig) of the header it was compiled with, and the library reads
 * and writes only that many bytes. Fields the host's header does not have take
 * their defaults; fields only the host has are left zero. So a host built
 * against an older or a newer asr_c_api.h works with this library.
 * asr_config_init_sized returns this library's sizeof(AsrConfig), or -1.
 * ASR_CONFIG_INIT / ASR_ENGINE_CREATE pass the size for you. */
ASR_API int32_t asr_config_init_sized(AsrConfig* config, int32_t struct_size);
ASR_API AsrEngine* asr_engine_create_sized(const AsrConfig* config, int32_t struct_size,
                                           const char* options);
#define ASR_CONFIG_INIT(cfg) asr_config_init_sized((cfg), (int32_t)sizeof(AsrConfig))
#define ASR_ENGINE_CREATE(cfg, options) asr_engine_create_sized((cfg), (int32_t)sizeof(AsrConfig), (options))

/* Effective settings as JSON (native option names; AsrConfig fields as
 * "struct:<field>"), after applying config=<json> and @p options exactly like
 * asr_engine_create_ex. Returns the full length (truncated to out_len - 1),
 * or -1 with the error text in @p out. */
ASR_API int asr_options_dump(const AsrConfig* config, const char* options,
                             char* out, int32_t out_len);

/**
 * Verify a distribution bundle. root = NULL → discover (option "root=",
 * $SHERPA_EMBED_ASR_ROOT, folder of this library or its parent, cwd).
 * Writes the missing files ('\n'-separated) into `missing` and returns their
 * count (0 = complete). Relative model paths in AsrConfig / options are
 * resolved against the same root.
 */
ASR_API int asr_bundle_check(const char* root, char* missing, int32_t missing_len);
/**
 * Packaging: write the ONNX model src optimized by the onnxruntime this
 * library runs on to dst (constant folding and fusions done once instead of
 * at every engine start; outputs unchanged). The file is tied to that
 * onnxruntime version: make it with the library you ship. 0, or -1 with the
 * reason in err.
 */
ASR_API int asr_optimize_model(const char* src, const char* dst, char* err, int32_t err_len);
/**
 * Apply a suite-format term dictionary (aliases + katakana fuzzy match) to
 * UTF-8 text, as finals do with option "dictionary=". Returns the result
 * length in bytes, or -1 (error message written to `out`).
 */
ASR_API int asr_dictionary_apply(const char* dictionary_path, const char* text, char* out,
                                 int32_t out_len);
ASR_API void asr_engine_destroy(AsrEngine* engine);

/** 1 when create/create_ex loaded the models (the engine is usable), else 0;
 *  a failed create still returns an engine so last_error can be read. */
ASR_API int asr_engine_is_ready(const AsrEngine* engine);
/** Non-fatal init warnings (missing optional models, ...), the text the
 *  engine_ready METRICS event carries in raw_text (that event fires before a
 *  callback can be set). Same buffer rules as asr_engine_stats_json. */
ASR_API int asr_engine_init_warnings(const AsrEngine* engine, char* out, int32_t out_len);
/** sizeof(AsrEvent) of this library: bindings compare it with their mirror.
 *  Events only grow at the end: a host built against a newer header reads a
 *  field only when ASR_EVENT_HAS(asr_event_struct_size(), field) (an older
 *  library does not fill it). */
ASR_API int32_t asr_event_struct_size(void);
#define ASR_EVENT_HAS(event_size, field) \
  ((size_t)(event_size) >= offsetof(AsrEvent, field) + sizeof(((AsrEvent*)0)->field))
/** sizeof(AsrConfig) of this library (same use as asr_event_struct_size). */
ASR_API int32_t asr_config_struct_size(void);

ASR_API void asr_engine_set_callback(AsrEngine* engine,
                                     AsrEventCallback callback,
                                     void* user_data);

/**
 * Push mono PCM float samples in [-1, 1] at the input rate: option
 * input_sample_rate (0 = AsrConfig.sample_rate, default 16000), 1000 to
 * 768000 Hz (a rate set in AsrConfig comes before a config= file's). Another rate than 16 kHz is converted inside (low-pass, state
 * kept between pushes, the last 1 ms at the flush), for every channel of
 * the calls below too; the event times stay seconds of the pushed audio.
 * The rate can change between streams: asr_engine_set_options(e,
 * "input_sample_rate=48000"). Returns 0 on success.
 * Broken input does not fail the stream: NaN / Inf samples become 0 and
 * samples outside [-1, 1] are clipped (stats_json "input_repaired" counts
 * the chunks that needed it; a wrong scale such as int16 values as float
 * shows there: it no longer fails, but the clipped audio rarely gives text).
 *
 * Option parallel_workers (default 1): 1 = finals are made inside this call
 * (events on the caller's thread). Any other value = one worker thread
 * makes them in stream order: push_pcm returns after the VAD / partials,
 * FINAL / SPEAKER / TURN / ... events come from the worker thread, partials
 * are skipped while finals wait. At most 32 utterances wait (then push_pcm
 * blocks; nothing is dropped). A worker failure is returned (-1, last_error)
 * by the next push_pcm / flush / drain until reset.
 */
ASR_API int asr_engine_push_pcm(AsrEngine* engine,
                                const float* samples,
                                int32_t num_samples);

/**
 * Several time-aligned input channels (docs/MULTICHANNEL_PLAN.md), each
 * num_samples long (float, at the input rate). Option input_mode:
 *   "mix" (default): their mean is pushed as one channel (= push_pcm). A
 *     channel in opposite phase to channel 0 is turned over first (stats_json
 *     input_inverted_channels).
 *   "separate": one microphone per speaker. Each channel passes only while
 *     it carries its own speaker (louder than the others by the gate), is
 *     transcribed on its own, and its finals carry spk_id = the channel's
 *     speaker (channel_speakers, default ch_0, ch_1, ...) and channel = its
 *     number; overlapping speech of two people comes out as two finals.
 *     Diarization is not used. The channel count is fixed by the first call
 *     until reset / flush.
 * Same threading and return values as asr_engine_push_pcm.
 */
ASR_API int asr_engine_push_pcm_channels(AsrEngine* engine,
                                         const float* const* channels,
                                         int32_t num_channels,
                                         int32_t num_samples);

/** Interleaved frames (WAV / sound card layout): num_frames * num_channels floats. */
ASR_API int asr_engine_push_pcm_interleaved(AsrEngine* engine,
                                            const float* frames,
                                            int32_t num_frames,
                                            int32_t num_channels);

/** Force-flush any buffered speech as a final segment. */
ASR_API int asr_engine_flush(AsrEngine* engine);
/**
 * Re-cluster every labeled piece of the session offline and emit
 * ASR_EVENT_RELABEL events (also done by flush unless option
 * relabel_on_flush=0). Live labels are unchanged. Returns the number of
 * events, or -1.
 */
ASR_API int asr_engine_relabel(AsrEngine* engine);
/** asr_engine_relabel with a known speaker count: the session is re-clustered
 *  by voice features to exactly num_speakers speakers (fewer only when the
 *  session has fewer voice groups); num_speakers <= 0 = automatic (same as
 *  asr_engine_relabel). Emits one final ASR_EVENT_RELABEL batch; returns the
 *  event count, -1 on error. Call after flush, before reset_diarization. */
ASR_API int asr_engine_relabel_speakers(AsrEngine* engine, int32_t num_speakers);

/**
 * Phase 19: export the session transcript (finals since the last
 * asr_engine_transcript_clear, with corrected speakers from the latest
 * relabel batch). format: "json" (with per-character times), "srt", "vtt"
 * or "txt". Writes up to out_len-1 bytes + NUL and returns the full length
 * in bytes (call with out=NULL to size the buffer), or -1 for a bad format.
 */
ASR_API int asr_engine_export(AsrEngine* engine, const char* format, char* out, int32_t out_len);
/** Forget the collected transcript (new meeting). */
ASR_API void asr_engine_transcript_clear(AsrEngine* engine);

/** Wait until every queued final is emitted (parallel_workers != 1;
 *  returns at once otherwise). 0 ok, -1 when one failed (last_error). */
ASR_API int asr_engine_drain(AsrEngine* engine);
/** Audio (s) queued for the finalization worker and not yet emitted. */
ASR_API double asr_engine_pending_sec(AsrEngine* engine);

/** New meeting: forget the speakers (numbering restarts at spk_0), the
 *  session transcript and open turns; keeps models and audio state. Call it
 *  between unrelated recordings / files (reset alone keeps the speakers and
 *  the time axis so a live session can continue): the next stream's event
 *  times start at 0. 0 ok, -1 when a queued final failed. */
ASR_API int asr_engine_reset_diarization(AsrEngine* engine);

/** Reset VAD/ASR buffers; keeps loaded models (waits for queued finals). */
ASR_API int asr_engine_reset(AsrEngine* engine);

/** Change options of a created engine ("k=v;..."). At run time only
 *  the partial cadence may change: emit_partials, partial_interval_sec,
 *  partial_clock, partial_max_duty, partial_growth (e.g. partials off for live capture,
 *  on for files), and between streams input_mode (mix | separate | array | auto;
 *  e.g. the mode auto found, for a short part decoded again). With a stream
 *  open (before flush / reset) another input_mode is -1, ASR_ERR_BUSY. Call it
 *  on the thread that pushes. After separate the speakers stay the channels'
 *  until asr_engine_reset_diarization. channel_xtc=0 | 1 may change too and takes
 *  effect from the next stream (off when the caller already removed the echo).
 *  channel_fixed_speakers=N likewise: with channel_diarization=1 (default) the first N
 *  channels keep their channel as the speaker (no voice work on them).
 *  Any other key: -1, nothing changes, last_error says which. 0 on success. */
ASR_API int asr_engine_set_options(AsrEngine* engine, const char* options);

ASR_API const char* asr_engine_last_error(const AsrEngine* engine);
ASR_API const char* asr_engine_provider_used(const AsrEngine* engine);
ASR_API int asr_engine_fell_back_to_cpu(const AsrEngine* engine);

/** Aggregate RTF: sum(wall) / sum(audio) over decoded segments. */
ASR_API double asr_engine_rtf(const AsrEngine* engine);

/** Cumulative counters of the engine as JSON (UTF-8, NUL-terminated, at
 *  most out_len - 1 bytes): {"audio_sec", "asr_wall_sec",
 *  "diarization_wall_sec", "punctuation_wall_sec", "segments",
 *  "embed_calls", "embed_cache_hits", "seg_calls", "seg_skips",
 *  "pool_workers", "pool_wait_sec", "pool_asr_threads"}. Returns the full length (call with
 *  out = NULL to size), -1 on error. */
ASR_API int asr_engine_stats_json(const AsrEngine* engine, char* out, int32_t out_len);
ASR_API int64_t asr_engine_segment_count(const AsrEngine* engine);

/** llm_session record of the engine as JSON (schema, language, ASR model,
 *  term dictionary; docs/LLM_INTERFACE.md), same buffer rules as
 *  asr_engine_stats_json. A host sends it once before the llm_context
 *  events. */
ASR_API int asr_engine_llm_session_json(const AsrEngine* engine, char* out, int32_t out_len);

/* Diarization: unbounded online clustering (soft_cap = RSS guard only). */
ASR_API int asr_diarization_available(void);
ASR_API void asr_diarization_set_soft_cap(AsrEngine* engine,
                                          int32_t max_prototypes);
ASR_API int32_t asr_diarization_speaker_count(const AsrEngine* engine);

/**
 * Live voiceprint (user naming). Distinct from host PCM
 * OnlineSpeakerClusterer::LabelSegment: asr_engine_label_speaker names the
 * piece overlapping [t0, t1] as speaker_id and emits ASR_EVENT_RELABEL.
 * Returns the relabel event count, or -1 (last_error). display_name may be
 * NULL. Identification is off unless diarization_backend=native|oed.
 */
ASR_API int asr_engine_voiceprint_available(const AsrEngine* engine);
ASR_API int asr_engine_label_speaker(AsrEngine* engine, double t0, double t1,
                                     const char* speaker_id,
                                     const char* display_name);
ASR_API int asr_engine_reject_speaker(AsrEngine* engine, double t0, double t1,
                                      const char* speaker_id);
ASR_API int asr_engine_unlabel_speaker(AsrEngine* engine, double t0, double t1);

/*
 * Speaker corrections while the meeting runs (docs/REALTIME_FEEDBACK.md).
 * They work with or without voiceprint. Each emits one batch of
 * ASR_EVENT_RELABEL events with text = "user" (every piece of the session:
 * spk_id = its id now, other_spk_id = the id it was emitted with,
 * speaker_name = the display name) so a host redraws the affected lines at
 * once; later automatic relabels ("live", "final") keep the corrected pieces.
 * Returns the number of relabel events, or -1 (last_error). Not allowed from
 * inside the event callback.
 */
/** One person was split in two: every piece of `from_id` becomes `into_id`. */
ASR_API int asr_engine_merge_speakers(AsrEngine* engine, const char* from_id, const char* into_id);
/** The piece overlapping [t0, t1] (event times) is `speaker_id`'s.
 *  NULL / "" = a new speaker; its id is written to new_id (when not NULL,
 *  up to new_id_len - 1 bytes). */
ASR_API int asr_engine_move_segment(AsrEngine* engine, double t0, double t1, const char* speaker_id,
                                    char* new_id, int32_t new_id_len);
/** diarization_deferred=1 (docs/SPEAKER_HOTWORD_PLAN.md S2/S3): finals and
 *  relabel rows show a person only from the user's answers, else "?".
 *  The pieces worth asking about, at most k (-1 = all), each >= min_sec:
 *  [{"t0","t1","why":"new_voice"|"uncertain","candidates":[{"speaker","score"}]}]
 *  (new voices first, oldest first; then the least sure). The answer is
 *  asr_engine_move_segment(t0, t1, person or NULL = a new person) and,
 *  for a new person, asr_engine_rename_speaker. */
ASR_API int asr_engine_label_requests_json(AsrEngine* engine, int32_t k, double min_sec, char* out, int32_t out_len);
/** Display name of a speaker ("" clears). Finals, speaker and relabel events
 *  carry it in speaker_name from now on; it follows merges and relabels. */
ASR_API int asr_engine_rename_speaker(AsrEngine* engine, const char* speaker_id, const char* display_name);
/** Speakers of the session by speaking time, JSON
 *  [{"id","name","seconds","pieces","first","last"}] (session seconds).
 *  Same buffer rules as asr_engine_stats_json. */
ASR_API int asr_engine_speakers_json(const AsrEngine* engine, char* out, int32_t out_len);

/*
 * Hotwords added while the session runs (docs/REALTIME_FEEDBACK.md): e.g. a
 * name or term the user just saw misrecognized. `terms` = one per line,
 * "term", "term:score" or "term<TAB>score" (score default hotwords_score,
 * less for short terms); replaces the previous live list ("" clears). They
 * apply to finals decoded from now on and to the correction re-decode; the
 * dictionary's terms stay. The recognizer is beam search from Init, so a new
 * list is used on the next decode with no rebuild wait ("pending" stays
 * false). Returns the number of terms the model can spell (the others are
 * listed as "rejected"), or -1.
 */
ASR_API int asr_engine_set_hotwords(AsrEngine* engine, const char* terms);
/** {"terms":[..],"rejected":[..],"active":bool,"pending":bool,"dictionary":bool};
 *  same buffer rules as asr_engine_stats_json. */
ASR_API int asr_engine_hotwords_json(const AsrEngine* engine, char* out, int32_t out_len);
/**
 * The user corrected a final on screen: the final overlapping [t0, t1]
 * (event times, its speech span) takes `text` in the session
 * transcript (exports use it). With learn_hotwords != 0 the words the edit
 * introduced (the differing span widened to its run of kanji / katakana /
 * Latin letters: "落雪" -> "落石" gives 落石; kana-only and punctuation edits
 * give none) join the live hotwords, so the following finals hear them.
 * added_json (may be NULL) gets the JSON array of the terms added.
 * Returns the number added (0 = only the text changed), -1 when no final
 * overlaps (last_error).
 */
ASR_API int asr_engine_edit_final(AsrEngine* engine, double t0, double t1, const char* text,
                                  int32_t learn_hotwords, char* added_json, int32_t added_len);
/** JSON array of {t0,t1,speaker,why,score}. Same buffer rules as stats_json. */
ASR_API int asr_engine_voiceprint_suggest(AsrEngine* engine, int32_t k,
                                          char* out, int32_t out_len);
/** Persist the voiceprint store, encrypted (docs/VOICEPRINT_ENCRYPTION.md).
 *  path NULL/"" uses voiceprint_store. With voiceprint_store set, enroll,
 *  delete and a user's label / reject / unlabel are already written at once;
 *  this is for a copy elsewhere, or a retry after a failed write. */
ASR_API int asr_engine_voiceprint_save(AsrEngine* engine, const char* path);
/** Erase one enrolled speaker (all its samples) from the store and rewrite
 *  the store file at once. Pieces this session already named keep the name.
 *  0, or -1 (last_error: unknown id, diarization off, store not writable). */
ASR_API int asr_engine_voiceprint_delete(AsrEngine* engine, const char* speaker_id);
/** Read voiceprint_store again now (changed through asr_voiceprint_db_* or
 *  another process). The engine also does this by itself on
 *  asr_engine_reset / asr_engine_reset_diarization and before each of its
 *  own changes to the store. 0, or -1 (last_error:
 *  diarization / voiceprints off, the store cannot be opened). */
ASR_API int asr_engine_voiceprint_reload(AsrEngine* engine);
/** JSON array of {id,name,samples,seconds,status}. */
ASR_API int asr_engine_voiceprint_profiles(const AsrEngine* engine, char* out,
                                           int32_t out_len);
/**
 * Pre-enroll from mono PCM (engine sample rate, typically 16 kHz).
 * Energy-trims and cuts 3 s windows into the OEDSTOR2 store; with
 * voiceprint_store set the store file is written at once (nothing is
 * enrolled when that write fails). Returns the number of samples added, or
 * -1 (last_error). display_name may be NULL.
 */
ASR_API int asr_engine_enroll_speaker(AsrEngine* engine, const float* samples,
                                      int32_t num_samples,
                                      const char* speaker_id,
                                      const char* display_name);

/*
 * The voiceprint store alone, without an engine (docs/VOICEPRINT_DB.md): the
 * library keeps the voiceprints, the host only names people. One person at a
 * time is enrolled, renamed, switched off or deleted; each change is written
 * at once, encrypted (docs/VOICEPRINT_ENCRYPTION.md), and a change another
 * holder made (another handle, an engine, another process) is read back
 * before it, so it is not undone. An engine with the same voiceprint_store
 * sees the change on its next asr_engine_reset / _reset_diarization or
 * asr_engine_voiceprint_reload.
 *
 * options: the engine's names, "k=v;k=v" (NULL = defaults):
 *   voiceprint_store    the file; relative = under the user folder
 *                       (asr_user_dir). Default "voiceprints.oed".
 *   user_dir, voiceprint_encrypt, voiceprint_key_file  as the engine
 *   root, embedding_model, embed_backend, trunk_model, head_model
 *                       the speaker model for enroll (the engine's; loaded
 *                       on the first enroll). Use the engine's model: enroll into
 *                       a store of another model is ASR_ERR_ACCESS_DENIED (list
 *                       and delete work); an engine does not use such a store.
 * open returns NULL only when out of memory. A store file that exists but
 * cannot be opened (another user / PC, a missing key, altered) is shown empty
 * and is never overwritten: asr_voiceprint_db_status says
 * ASR_ERR_ACCESS_DENIED and every change is refused.
 *
 * Return values: ASR_OK / a count / a JSON length (>= 0), or an AsrErrorCode
 * (< 0) with the reason in asr_voiceprint_db_last_error. JSON results use the
 * buffer rules of asr_engine_stats_json.
 *  list:   [{"id","name","samples","seconds","status":"active"|"inactive"}]
 *  get:    {"id","name","samples","seconds","status","active",
 *           "sample_list":[{"id","source","condition","seconds","weight",
 *                           "state":"active"|"pending"|"excluded"|"negative"}]}
 *          ASR_ERR_NOT_FOUND when there is no such person
 *  enroll: mono float PCM at sample_rate (resampled to 16 kHz); adds to the
 *          person (created on first use). Returns the samples added.
 *          ASR_ERR_NOT_READY: the speaker model is not there.
 *  enroll_file: an audio file (asr_audio_decode_file formats), mixed to mono
 *  delete: the person and every sample. remove_sample: one sample (the last
 *          one takes the person with it). rename / set_active: the person.
 */
typedef struct AsrVoiceprintDb AsrVoiceprintDb;
ASR_API AsrVoiceprintDb* asr_voiceprint_db_open(const char* options);
ASR_API void asr_voiceprint_db_close(AsrVoiceprintDb* db);
ASR_API const char* asr_voiceprint_db_last_error(const AsrVoiceprintDb* db);
ASR_API int asr_voiceprint_db_status(AsrVoiceprintDb* db);
ASR_API int asr_voiceprint_db_path(const AsrVoiceprintDb* db, char* out, int32_t out_len);
ASR_API int asr_voiceprint_db_reload(AsrVoiceprintDb* db);
ASR_API int asr_voiceprint_db_list(AsrVoiceprintDb* db, char* out, int32_t out_len);
ASR_API int asr_voiceprint_db_get(AsrVoiceprintDb* db, const char* speaker_id, char* out, int32_t out_len);
ASR_API int asr_voiceprint_db_enroll(AsrVoiceprintDb* db, const float* samples, int64_t num_samples,
                                     int32_t sample_rate, const char* speaker_id, const char* display_name);
ASR_API int asr_voiceprint_db_enroll_file(AsrVoiceprintDb* db, const char* path, const char* speaker_id,
                                          const char* display_name);
ASR_API int asr_voiceprint_db_delete(AsrVoiceprintDb* db, const char* speaker_id);
ASR_API int asr_voiceprint_db_remove_sample(AsrVoiceprintDb* db, const char* speaker_id, const char* sample_id);
ASR_API int asr_voiceprint_db_rename(AsrVoiceprintDb* db, const char* speaker_id, const char* display_name);
ASR_API int asr_voiceprint_db_set_active(AsrVoiceprintDb* db, const char* speaker_id, int32_t active);

/*
 * Same-reading spellings the 正文化 stage was not sure of (docs/HOMOPHONE.md).
 * asr_engine_homophones_json: the pending decision points,
 * [{"id","final","at","len","reading","current","options":[{"text","p"}]}]
 * ("final" = turn_index of the final's ASR_EVENT_NORMALIZED, at / len in code
 * points of its text; p = masked-estimate probability, most likely first).
 * A host shows them as [原価/喧嘩/other]. They also arrive in the
 * "choices" array of the NORMALIZED event's correction_options.
 * asr_engine_choose_homophone: the user's pick (an option's text, or any
 * other text). The final's text changes, every pending point of the session
 * is estimated again with the pick as evidence, and the ones now above
 * homophone_confirm_prob are decided too: one ASR_EVENT_NORMALIZED per final
 * that changed (text = the new text, raw_text = the old one), exports follow.
 * Returns the number of finals changed (0 = the text was already that), -1
 * (last_error) for an unknown id. Not allowed from inside the event callback.
 */
ASR_API int asr_engine_homophones_json(AsrEngine* engine, char* out, int32_t out_len);
ASR_API int asr_engine_choose_homophone(AsrEngine* engine, int64_t choice_id, const char* text);
/** The user's picks so far ("reading\tspelling\tnats" lines; kept across
 *  reset_diarization while homophone_keep_evidence=1) — a host saves them and
 *  gives them back to a later engine with asr_engine_add_homophone_evidence
 *  (returns the lines taken, -1 when the text stages are off). */
ASR_API int asr_engine_homophone_evidence(AsrEngine* engine, char* out, int32_t out_len);
ASR_API int asr_engine_add_homophone_evidence(AsrEngine* engine, const char* lines);

/*
 * The text core alone, without a recognizer (docs/HOMOPHONE.md): 正文化, the
 * masked estimate and the homophone choices on text the host has. options:
 * "root=<install root>;seibunka_dict=...;homophone_confirm_prob=..." (the
 * engine's option names, schema defaults). JSON results use the buffer rules
 * of asr_engine_stats_json (return = full length, -1 on error).
 *  normalize: one final → {"final":id,"text","marked":"…[a/b/other]…",
 *             "edits":{"applied","suggestions"},"choices":[…]}
 *  choose:    [{"final","by":"user"|"auto","before","text","choices":[ids]}]
 *  pending:   every pending choice of the session
 *  final:     a final's current text (marked != 0: with [a/b/other])
 *  mask_probs: P(option) for the slot between left and right; options are
 *             separated by '\n' → [p, …]
 */
typedef struct AsrText AsrText;
ASR_API AsrText* asr_text_create(const char* options);
ASR_API void asr_text_destroy(AsrText* text);
ASR_API const char* asr_text_last_error(const AsrText* text);
ASR_API int asr_text_normalize(AsrText* text, const char* final_text, char* out, int32_t out_len);
ASR_API int asr_text_choose(AsrText* text, int64_t choice_id, const char* choice, char* out, int32_t out_len);
ASR_API int asr_text_pending(AsrText* text, char* out, int32_t out_len);
ASR_API int asr_text_final(AsrText* text, int64_t final_id, int32_t marked, char* out, int32_t out_len);
ASR_API int asr_text_mask_probs(AsrText* text, const char* left, const char* options, const char* right, char* out,
                                int32_t out_len);
ASR_API void asr_text_reset(AsrText* text);

/* Retired polish ABI (always unavailable / no-op). Use llm_context instead. */
ASR_API int asr_polish_available(void); /* always 0 */
ASR_API int asr_polish_request(AsrEngine* engine,
                               AsrPolishLevel level,
                               const char* text); /* always -1 */

/* ---- Storage (docs/STORAGE.md) ------------------------------------------
 * Paths: an absolute path is used as it is; a relative one is under the user
 * data folder: option user_dir, else env SHERPA_EMBED_ASR_USER_DIR, else
 * %LOCALAPPDATA%\sherpa-embed-asr (Windows), ~/Library/Application Support/
 * sherpa-embed-asr (macOS), $XDG_DATA_HOME/sherpa-embed-asr (others).
 * Sealing: a passphrase (non-NULL, non-empty) makes the file open anywhere
 * with it (PBKDF2-HMAC-SHA256 + AES-256-GCM); without one the file is sealed
 * for this user on this machine (DPAPI / <user dir>/keys/device.key).
 * Every call returns 0 or -1 (last_error; a warning may be left on success). */

/* The user data folder for `user_dir` (NULL / "" = env / platform default).
 * Returns its full length in bytes (out holds it when shorter than out_len). */
ASR_API int asr_user_dir(const char* user_dir, char* out, int32_t out_len);

/* Any user file sealed the library's way (SEAFIL01 in SEASEC01): for hosts
 * that keep their own data (a saved transcript, its audio) next to the
 * library's. passphrase NULL / "" = the device key of user_dir. They return
 * ASR_OK or an AsrErrorCode (< 0); err (may be NULL) gets the reason. asr_file_unseal also reads a plain SEAFIL01 file;
 * *out is freed with asr_buffer_free. asr_seal_available: 1 when this build
 * can encrypt (Windows CNG + DPAPI, or OpenSSL). */
ASR_API int asr_seal_available(void);
ASR_API int asr_file_seal(const char* user_dir, const char* path, const void* data, int64_t n,
                          const char* passphrase, char* err, int32_t err_len);
ASR_API int asr_file_unseal(const char* user_dir, const char* path, const char* passphrase, void** out,
                            int64_t* n, char* err, int32_t err_len);
ASR_API void asr_buffer_free(void* p);

/* Audio files without an engine (docs/LIBRARY.md): WAV / W64 / RF64 / AIFF,
 * FLAC, MP3, Ogg Vorbis, CAF (linear PCM); M4A / MP4 / AAC / WMA through the OS
 * on Windows (Media Foundation; files only). The kind comes from the bytes.
 * *samples: interleaved float frames in [-1, 1] at the file's own rate and
 * channel count (*frames, *channels, *sample_rate), freed with asr_buffer_free.
 * format (may be NULL) gets "WAV" / "FLAC" / "MP3" / "OGG" / "AIFF" / "CAF" /
 * "AAC" / "WMA" ... Returns ASR_OK or an AsrErrorCode: ASR_ERR_NOT_FOUND,
 * ASR_ERR_IO, ASR_ERR_FORMAT (not audio / damaged / over 1 GiB of samples,
 * about 46 min of 48 kHz stereo: read those with asr_audio_reader_*),
 * ASR_ERR_UNSUPPORTED (a codec this platform cannot decode, e.g. AAC outside
 * Windows, Ogg Opus). */
ASR_API int asr_audio_decode_file(const char* path, float** samples, int64_t* frames, int32_t* channels,
                                  int32_t* sample_rate, char* format, int32_t format_len, char* err,
                                  int32_t err_len);
ASR_API int asr_audio_decode_memory(const void* data, int64_t n, float** samples, int64_t* frames,
                                    int32_t* channels, int32_t* sample_rate, char* format, int32_t format_len,
                                    char* err, int32_t err_len);

/* An audio file block by block, for long recordings on a small machine:
 * the samples are never held whole (see below). Same kinds, samples and
 * errors as asr_audio_decode_file.
 *  open: *frames = the length the file states, or -1 when it does not
 *        (MP3). format / err may be NULL. Close with asr_audio_reader_close.
 *  read: up to max_frames interleaved frames into buf (max_frames * channels
 *        floats); *got = 0 at the end. A cut-off or damaged file fails at
 *        its end (ASR_ERR_FORMAT), after the frames that were there. The end
 *        and a failure are kept: later reads give *got = 0, or the same error.
 *  status: ASR_AUDIO_READING / _ENDED (the whole file, its end checks
 *        passed) / _FAILED, the frames read so far, and the frames of silence
 *        put in for gaps the OS decoder reported (the time axis kept).
 * Every output is set, also on an error. WAV / FLAC / MP3 / CAF are read in
 * place, Ogg Vorbis from its compressed bytes (files up to 512 MB), M4A /
 * AAC / WMA through the OS decoder (Windows): the samples are never held whole.
 * One reader is used from one thread at a time. An M4A / AAC / WMA reader is
 * opened, read and closed on one thread (the OS decoder's COM set-up belongs
 * to it): a read from another thread fails with ASR_ERR_INVALID_ARGUMENT.
 * Closed from another thread (a .NET finalizer, a Python GC on another
 * thread), the decoder is still released; only the opening thread's COM
 * set-up is left as it was (COM is reference counted per thread, and it ends
 * with that thread). Close on the opening thread to undo it at once.
 * Sample rates 1 kHz to 768 kHz, 1 to 64 channels. */
enum { ASR_AUDIO_READING = 0, ASR_AUDIO_ENDED = 1, ASR_AUDIO_FAILED = 2 };
typedef struct AsrAudioReader AsrAudioReader;
ASR_API int asr_audio_reader_open(const char* path, AsrAudioReader** reader, int32_t* channels,
                                  int32_t* sample_rate, int64_t* frames, char* format, int32_t format_len,
                                  char* err, int32_t err_len);
ASR_API int asr_audio_reader_read(AsrAudioReader* reader, float* buf, int64_t max_frames, int64_t* got,
                                  char* err, int32_t err_len);
ASR_API int asr_audio_reader_status(const AsrAudioReader* reader, int32_t* state, int64_t* frames_read,
                                    int64_t* silence_frames);
ASR_API void asr_audio_reader_close(AsrAudioReader* reader);

/* How a file is written (or-ed into flags). Default: settings packs are
 * sealed only when they hold voiceprints, saved sessions always. */
enum {
  ASR_STORE_PLAIN = 1 << 16, /* never sealed without a passphrase (the host encrypts) */
  ASR_STORE_SEAL = 1 << 17   /* sealed even without voiceprints */
};

/* User settings pack SEASET01 (docs/SETTINGS_PACK.md): dictionary, hotwords,
 * homophone evidence, speakers, voiceprints, options dump.
 * flags: ASR_SETTINGS_* bitmask (0 = all) | ASR_STORE_*. */
enum {
  ASR_SETTINGS_OPTIONS = 1,
  ASR_SETTINGS_DICTIONARY = 2,
  ASR_SETTINGS_HOTWORDS = 4,
  ASR_SETTINGS_HOMOPHONE = 8,
  ASR_SETTINGS_SPEAKERS = 16,
  ASR_SETTINGS_VOICEPRINTS = 32,
  ASR_SETTINGS_ALL = 63
};
ASR_API int asr_engine_export_settings(AsrEngine* engine, const char* path, int32_t flags);
ASR_API int asr_engine_import_settings(AsrEngine* engine, const char* path, int32_t flags);
ASR_API int asr_engine_export_settings_ex(AsrEngine* engine, const char* path, int32_t flags, const char* passphrase);
ASR_API int asr_engine_import_settings_ex(AsrEngine* engine, const char* path, int32_t flags, const char* passphrase);

/* Saved session SEASES01: a transcription to go on with later or elsewhere —
 * the transcript, the session's speakers (voice features, merges, names,
 * pinned pieces), the recorded audio (option session_audio) and the text
 * settings. flags: ASR_SESSION_* (0 = all) | ASR_STORE_PLAIN.
 * Import replaces the engine's session (no stream may be open); the next
 * stream continues its time axis. The voiceprint store is not in it. */
enum {
  ASR_SESSION_TRANSCRIPT = 1,
  ASR_SESSION_SPEAKERS = 2,
  ASR_SESSION_AUDIO = 4,
  ASR_SESSION_SETTINGS = 8,
  ASR_SESSION_ALL = 15
};
ASR_API int asr_engine_export_session(AsrEngine* engine, const char* path, int32_t flags, const char* passphrase);
ASR_API int asr_engine_import_session(AsrEngine* engine, const char* path, int32_t flags, const char* passphrase);
/* the recorded session audio as one 16 kHz mono WAV (owner-only, plain) */
ASR_API int asr_engine_save_session_audio(AsrEngine* engine, const char* path);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* SHERPA_EMBED_ASR_ASR_C_API_H_ */

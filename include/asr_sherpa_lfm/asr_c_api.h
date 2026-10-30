/**
 * @file asr_c_api.h
 * @brief Stable C ABI for asr-sherpa-lfm (Phase 1 MVP).
 *
 * Product embedding surface for Windows DX / C#. Python is measurement-only.
 */
#ifndef ASR_SHERPA_LFM_ASR_C_API_H_
#define ASR_SHERPA_LFM_ASR_C_API_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) || defined(__CYGWIN__)
#  ifdef ASR_SHERPA_LFM_BUILD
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
  ASR_EVENT_POLISHED = 4,  /* Phase 4: LFM3 async (keba/filler/normalize/summary) */
  ASR_EVENT_METRICS = 5,
  ASR_EVENT_ERROR = 6,
  ASR_EVENT_TURN = 7       /* suite TurnEvent: opened|updated|closed */
} AsrEventType;

/*
 * Backend: LiquidAI LFM3-1.7B (not LFM2.5). Async only — never blocks ASR
 * partial/final. See docs/PHASE4_LFM3_POLISH.md.
 */
typedef enum AsrPolishLevel {
  ASR_POLISH_OFF = 0,
  ASR_POLISH_KEBA = 1,      /* ケバ取り */
  ASR_POLISH_FILLER = 2,    /* フィラー除去 */
  ASR_POLISH_NORMALIZE = 3, /* 正文化 */
  ASR_POLISH_SUMMARIZE = 4, /* 要約（窓） */
  /* Legacy aliases (same numeric values as keba/filler/normalize). */
  ASR_POLISH_A = 1,
  ASR_POLISH_B = 2,
  ASR_POLISH_C = 3
} AsrPolishLevel;

/**
 * Engine configuration. Paths are UTF-8. Zero/empty fields use defaults.
 * provider default: "openvino:configs/openvino-cpu.config" (product path).
 * On OpenVINO init failure the engine falls back to "cpu".
 */
typedef struct AsrConfig {
  const char* model_dir;          /* JA Zipformer directory */
  const char* vad_model_path;     /* silero_vad.int8.onnx */
  const char* tokens_path;        /* optional override; else model_dir/tokens.txt */
  const char* encoder_path;       /* optional; else INT8 under model_dir */
  const char* decoder_path;
  const char* joiner_path;
  const char* provider;           /* "openvino:..." DEFAULT; or "cpu" */
  const char* openvino_config;    /* optional OV key=value file */
  int32_t sample_rate;            /* default 16000 */
  int32_t num_threads_asr;        /* 1..2 recommended */
  int32_t enable_diarization;     /* MVP: ignored (stub) */
  int32_t max_speakers;           /* 0 = unbounded soft-cap later */
  AsrPolishLevel polish_level;    /* async LFM3; off = disabled */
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
} AsrEvent;

typedef void (*AsrEventCallback)(const AsrEvent* event, void* user_data);

typedef struct AsrEngine AsrEngine;

/** Fill config with product defaults (OpenVINO on, JA, RTF warn 1.2). */
ASR_API void asr_config_init_defaults(AsrConfig* config);

/**
 * ~3.8 GB laptop profile: 1 ASR thread, polish off, diarization off.
 * Same JA Zipformer INT8 paths as defaults; prefer for low RSS hosts.
 */
ASR_API void asr_config_init_low_mem(AsrConfig* config);

ASR_API AsrEngine* asr_engine_create(const AsrConfig* config);
ASR_API void asr_engine_destroy(AsrEngine* engine);

ASR_API void asr_engine_set_callback(AsrEngine* engine,
                                     AsrEventCallback callback,
                                     void* user_data);

/**
 * Push mono PCM float samples in [-1, 1]. sample_rate must match config
 * (16 kHz) or be resampled by the caller. Returns 0 on success.
 */
ASR_API int asr_engine_push_pcm(AsrEngine* engine,
                                const float* samples,
                                int32_t num_samples);

/** Force-flush any buffered speech as a final segment. */
ASR_API int asr_engine_flush(AsrEngine* engine);

/** Reset VAD/ASR buffers; keeps loaded models. */
ASR_API int asr_engine_reset(AsrEngine* engine);

ASR_API const char* asr_engine_last_error(const AsrEngine* engine);
ASR_API const char* asr_engine_provider_used(const AsrEngine* engine);
ASR_API int asr_engine_fell_back_to_cpu(const AsrEngine* engine);

/** Aggregate RTF: sum(wall) / sum(audio) over decoded segments. */
ASR_API double asr_engine_rtf(const AsrEngine* engine);
ASR_API int64_t asr_engine_segment_count(const AsrEngine* engine);

/* Diarization: unbounded online clustering (soft_cap = RSS guard only). */
ASR_API int asr_diarization_available(void);
ASR_API void asr_diarization_set_soft_cap(AsrEngine* engine,
                                          int32_t max_prototypes);
ASR_API int32_t asr_diarization_speaker_count(const AsrEngine* engine);

/* Phase 4: async LFM3 polish (llama-server). Never blocks push_pcm. */
ASR_API int asr_polish_available(void);
ASR_API int asr_polish_request(AsrEngine* engine,
                               AsrPolishLevel level,
                               const char* text);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ASR_SHERPA_LFM_ASR_C_API_H_ */

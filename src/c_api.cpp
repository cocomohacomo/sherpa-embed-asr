/**
 * @file c_api.cpp
 * @brief C ABI (asr_c_api.h): thin, exception-safe wrappers over Engine.
 */
#include "sherpa_embed_asr/asr_c_api.h"
#include "error_code.hpp"
#include "text_format.hpp"
#include "sherpa_embed_asr/campplus_trunk.hpp"
#include <vector>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <string>

#include "engine_options.hpp"
#include "sherpa_embed_asr/config.hpp"
#include "sherpa_embed_asr/engine.hpp"
#include "sherpa_embed_asr/install_root.hpp"
#include "sherpa_embed_asr/textpost.hpp"
#include "user_dir.hpp"
#include "error_code.hpp"
#include "archive.hpp"
#include "audio_decode.hpp"
#include "file_io.hpp"

/* ---- C ABI ------------------------------------------------------------- */

using sherpa_embed_asr::Engine;

struct AsrEngine {
  Engine core;
};

namespace {

/* Caller buffer ← NUL-terminated UTF-8 (out_len - 1 bytes at most). A
 * truncated copy never ends inside a multi-byte character (C# / Python
 * decode the buffer as UTF-8). Returns the full length in bytes. */
int CopyOut(const std::string& text, char* out, int32_t out_len) {
  if (out && out_len > 0) {
    size_t n = std::min(text.size(), static_cast<size_t>(out_len - 1));
    if (n < text.size()) {
      while (n > 0 && (static_cast<unsigned char>(text[n]) & 0xC0) == 0x80) --n;
    }
    std::memcpy(out, text.data(), n);
    out[n] = '\0';
  }
  return static_cast<int>(std::min<size_t>(text.size(), static_cast<size_t>(INT32_MAX)));
}

/* No C++ exception may cross the C ABI (it would terminate the host
 * process): run body, map an exception to on_error + last_error. */
template <class R, class F>
R Guarded(AsrEngine* engine, R on_error, F&& body) noexcept {
  sherpa_embed_asr::ClearErrorCode(); /* a code noted by an earlier call never names this one's failure */
  try {
    return body();
  } catch (const std::exception& ex) {
    if (engine) {
      try {
        engine->core.SetLastError(std::string("native exception: ") + ex.what(), ASR_ERR_INTERNAL);
      } catch (...) {
      }
    }
  } catch (...) {
    if (engine) {
      try {
        engine->core.SetLastError("native exception", ASR_ERR_INTERNAL);
      } catch (...) {
      }
    }
  }
  return on_error;
}

/* Mutating calls from inside the event callback would deadlock (emit lock,
 * finalization back-pressure) or re-enter the stream state. */
bool RejectInCallback(AsrEngine* engine) {
  if (!engine->core.InCallback()) return false;
  engine->core.SetLastError("not allowed from inside the event callback", ASR_ERR_BUSY);
  return true;
}

}  // namespace

namespace {
/* the storage calls: engine + path, not from the event callback */
template <typename F>
int StorageCall(AsrEngine* engine, const char* path, F body) {
  if (!engine) return -1;
  if (!path || !*path) {
    engine->core.SetLastError("path required", ASR_ERR_INVALID_ARGUMENT);
    return -1;
  }
  if (RejectInCallback(engine)) return -1;
  return Guarded(engine, -1, [&] { return body() ? 0 : -1; });
}

std::string Pass(const char* p) { return p ? std::string(p) : std::string(); }

}  // namespace

extern "C" {

#ifndef SHERPA_EMBED_ASR_VERSION_STRING
#define SHERPA_EMBED_ASR_VERSION_STRING "0.20.0"
#endif
/* Single source: CMake project(VERSION) → asr_version(), package config, .pc */
ASR_API const char* asr_version(void) { return SHERPA_EMBED_ASR_VERSION_STRING; }

ASR_API void asr_config_init_defaults(AsrConfig* config) {
  if (!config) {
    return;
  }
  memset(config, 0, sizeof(*config));
  /* Defaults from config_schema.json (the strings live in the embedded
   * schema for the life of the process). Model file paths stay NULL: the
   * engine joins the schema's file names with model_dir. A broken schema
   * (caught by the tests) leaves the struct zeroed instead of throwing
   * across the C ABI; engine creation then reports the missing model. */
  try {
    using sherpa_embed_asr::SchemaBool;
    using sherpa_embed_asr::SchemaDefault;
    using sherpa_embed_asr::SchemaFloat;
    using sherpa_embed_asr::SchemaInt;
    config->model_dir = SchemaDefault("model_dir").c_str();
    config->vad_model_path = SchemaDefault("vad_model_path").c_str();
    config->provider = SchemaDefault("provider").c_str(); /* the only provider; others fail init */
    config->sample_rate = SchemaInt("sample_rate");
    config->num_threads_asr = SchemaInt("num_threads_asr");
    config->enable_diarization = SchemaBool("enable_diarization") ? 1 : 0;
    config->max_speakers = SchemaInt("max_speakers");
    config->polish_level = sherpa_embed_asr::PolishLevelFromText(SchemaDefault("polish_level"));
    config->max_speech_sec = SchemaFloat("max_speech_sec");
    config->rtf_warn_threshold = SchemaFloat("rtf_warn_threshold");
    config->debug = SchemaBool("debug") ? 1 : 0;
  } catch (...) {
    memset(config, 0, sizeof(*config));
  }
}

ASR_API void asr_config_init_low_mem(AsrConfig* config) {
  asr_config_init_defaults(config);
  if (!config) {
    return;
  }
  /* Target: i5-10310U / ~3.8 GB visible RAM. */
  config->num_threads_asr = 1;
  config->enable_diarization = 0;
  config->max_speakers = 0;
  config->polish_level = ASR_POLISH_OFF;
  config->max_speech_sec = 15.f;
}

ASR_API AsrEngine* asr_engine_create_ex(const AsrConfig* config, const char* options) {
  AsrConfig defaults;
  asr_config_init_defaults(&defaults);
  const AsrConfig* use = config ? config : &defaults;
  AsrEngine* engine = nullptr;
  try {
    engine = new AsrEngine();
  } catch (...) {
    return nullptr; /* out of memory: nothing to report last_error on */
  }
  /* A failed Init keeps the object so the caller can read last_error. */
  Guarded(engine, false, [&] { return engine->core.Init(*use, options); });
  return engine;
}

ASR_API int asr_options_dump(const AsrConfig* config, const char* options, char* out, int32_t out_len) {
  return Guarded(static_cast<AsrEngine*>(nullptr), -1, [&]() -> int {
  AsrConfig defaults;
  asr_config_init_defaults(&defaults);
  sherpa_embed_asr::PreparedConfig prep;
  std::string text;
  if (!sherpa_embed_asr::PrepareConfig(config ? *config : defaults, options, &prep)) {
    text = prep.error;
    CopyOut(text, out, out_len);
    return -1;
  }
  sherpa_embed_asr::ApplyOwnedStrings(prep.owned, &prep.cfg);
  sherpa_embed_asr::EngineOptionsNative opt;
  std::string unknown;
  sherpa_embed_asr::ParseOptions(prep.options.c_str(), &opt, &unknown);
  /* JSON string body: quotes, backslashes and control characters escaped
   * (unknown option keys come straight from the caller). */
  const auto esc = [](const std::string& in) { return sherpa_embed_asr::JsonEscape(in); };
  text = "{";
  bool first = true;
  for (const auto& kv : sherpa_embed_asr::DumpOptions(opt, prep.cfg)) {
    text += (first ? "\"" : ",\"") + esc(kv.first) + "\":\"" + esc(kv.second) + "\"";
    first = false;
  }
  text += ",\"_unknown\":\"" + esc(unknown) + "\"}";
  return CopyOut(text, out, out_len);
  });
}

ASR_API int asr_optimize_model(const char* src, const char* dst, char* err, int32_t err_len) {
  std::string e;
  bool ok = false;
  try {
    ok = src && dst && sherpa_embed_asr::OptimizeOnnxModel(src, dst, &e);
  } catch (const std::exception& ex) {
    e = ex.what();
  } catch (...) {
    e = "asr_optimize_model: unknown error";
  }
  if (!ok && err && err_len > 0) std::snprintf(err, static_cast<size_t>(err_len), "%s", e.c_str());
  return ok ? 0 : -1;
}

ASR_API int asr_bundle_check(const char* root, char* missing, int32_t missing_len) {
  return Guarded(static_cast<AsrEngine*>(nullptr), -1, [&]() -> int {
  const std::string r = sherpa_embed_asr::DiscoverInstallRoot(root ? root : "");
  std::string out;
  int count = 0;
  for (const auto& f : sherpa_embed_asr::BundleRequiredFiles()) {
    /* "a|b": either file will do */
    bool found = false;
    for (size_t pos = 0; pos <= f.size() && !found;) {
      const size_t bar = f.find('|', pos);
      const std::string one = f.substr(pos, bar == std::string::npos ? std::string::npos : bar - pos);
      found = sherpa_embed_asr::PathExists(sherpa_embed_asr::ResolveUnder(r, one));
      if (bar == std::string::npos) break;
      pos = bar + 1;
    }
    if (!found) {
      ++count;
      out += f + "\n";
    }
  }
  CopyOut(out, missing, missing_len);
  return count;
  });
}

ASR_API int asr_dictionary_apply(const char* dictionary_path, const char* text, char* out,
                                 int32_t out_len) {
  return Guarded(static_cast<AsrEngine*>(nullptr), -1, [&]() -> int {
  sherpa_embed_asr::TermDictionaryNative dict;
  std::string err;
  if (!dictionary_path || !dict.Load(dictionary_path, &err)) {
    CopyOut(err, out, out_len);
    return -1;
  }
  const std::string res = dict.Apply(text ? text : "");
  return CopyOut(res, out, out_len);
  });
}

ASR_API int32_t asr_config_init_sized(AsrConfig* config, int32_t struct_size) {
  if (!config || struct_size <= 0) return -1;
  AsrConfig full;
  asr_config_init_defaults(&full);
  const size_t n = std::min(static_cast<size_t>(struct_size), sizeof(AsrConfig));
  std::memcpy(config, &full, n);
  if (static_cast<size_t>(struct_size) > n) /* the host's newer fields: zero = default */
    std::memset(reinterpret_cast<char*>(config) + n, 0, static_cast<size_t>(struct_size) - n);
  return static_cast<int32_t>(sizeof(AsrConfig));
}

ASR_API AsrEngine* asr_engine_create_sized(const AsrConfig* config, int32_t struct_size, const char* options) {
  if (!config) return asr_engine_create_ex(nullptr, options);
  if (struct_size <= 0) return nullptr;
  /* only the bytes the host has; the rest are this library's defaults */
  AsrConfig full;
  asr_config_init_defaults(&full);
  std::memcpy(&full, config, std::min(static_cast<size_t>(struct_size), sizeof(AsrConfig)));
  return asr_engine_create_ex(&full, options);
}

ASR_API AsrEngine* asr_engine_create(const AsrConfig* config) {
  return asr_engine_create_ex(config, nullptr);
}

ASR_API void asr_engine_destroy(AsrEngine* engine) {
  /* From inside its own callback the engine is still running on this
   * thread: leak it rather than free the stack under the caller. */
  if (!engine || RejectInCallback(engine)) return;
  delete engine;
}

ASR_API int asr_engine_is_ready(const AsrEngine* engine) {
  return engine && engine->core.Ready() ? 1 : 0;
}

ASR_API int asr_engine_init_warnings(const AsrEngine* engine, char* out, int32_t out_len) {
  if (!engine) return -1;
  return Guarded(const_cast<AsrEngine*>(engine), -1,
                 [&]() -> int { return CopyOut(engine->core.InitWarnings(), out, out_len); });
}

ASR_API int32_t asr_event_struct_size(void) { return static_cast<int32_t>(sizeof(AsrEvent)); }

ASR_API int32_t asr_config_struct_size(void) { return static_cast<int32_t>(sizeof(AsrConfig)); }

ASR_API void asr_engine_set_callback(AsrEngine* engine,
                                     AsrEventCallback callback,
                                     void* user_data) {
  if (!engine || RejectInCallback(engine)) {
    return;
  }
  Guarded(engine, 0, [&] {
    engine->core.SetCallback(callback, user_data);
    return 0;
  });
}

ASR_API int asr_engine_push_pcm(AsrEngine* engine,
                                const float* samples,
                                int32_t num_samples) {
  if (!engine) {
    return -1;
  }
  if (RejectInCallback(engine)) return -1;
  return Guarded(engine, -1, [&] { return engine->core.PushPcm(samples, num_samples) ? 0 : -1; });
}

ASR_API int asr_engine_push_pcm_channels(AsrEngine* engine, const float* const* channels, int32_t num_channels,
                                         int32_t num_samples) {
  if (!engine) return -1;
  if (RejectInCallback(engine)) return -1;
  return Guarded(engine, -1,
                 [&] { return engine->core.PushChannels(channels, num_channels, num_samples) ? 0 : -1; });
}

ASR_API int asr_engine_push_pcm_interleaved(AsrEngine* engine, const float* frames, int32_t num_frames,
                                            int32_t num_channels) {
  if (!engine) return -1;
  if (RejectInCallback(engine)) return -1;
  return Guarded(engine, -1, [&] {
    if (!frames || num_frames <= 0 || num_channels <= 0 || num_channels > 64) {
      engine->core.PushPcm(nullptr, 0); /* sets the error */
      return -1;
    }
    /* de-interleave 1 s at a time (PushChannels' own frame): memory stays
     * one second per channel, whatever the push length */
    constexpr int64_t kBlock = 16000;
    const int64_t blk = std::min<int64_t>(kBlock, num_frames);
    std::vector<std::vector<float>> planes(static_cast<size_t>(num_channels),
                                           std::vector<float>(static_cast<size_t>(blk)));
    std::vector<const float*> ptr;
    for (const auto& p : planes) ptr.push_back(p.data());
    for (int64_t at = 0; at < num_frames; at += kBlock) {
      const int64_t n = std::min<int64_t>(kBlock, num_frames - at);
      const float* src = frames + static_cast<size_t>(at) * static_cast<size_t>(num_channels);
      for (int64_t i = 0; i < n; ++i)
        for (int32_t c = 0; c < num_channels; ++c)
          planes[static_cast<size_t>(c)][static_cast<size_t>(i)] = src[static_cast<size_t>(i) * num_channels + c];
      if (!engine->core.PushChannels(ptr.data(), num_channels, static_cast<int32_t>(n))) return -1;
    }
    return 0;
  });
}

ASR_API int asr_engine_flush(AsrEngine* engine) {
  if (!engine) {
    return -1;
  }
  if (RejectInCallback(engine)) return -1;
  return Guarded(engine, -1, [&] { return engine->core.Flush() ? 0 : -1; });
}

ASR_API int asr_engine_relabel(AsrEngine* engine) {
  if (!engine) {
    return -1;
  }
  if (RejectInCallback(engine)) return -1;
  return Guarded(engine, -1, [&]() -> int { return engine->core.Relabel(); });
}

ASR_API int asr_engine_relabel_speakers(AsrEngine* engine, int32_t num_speakers) {
  if (!engine) {
    return -1;
  }
  if (RejectInCallback(engine)) return -1;
  return Guarded(engine, -1, [&]() -> int { return engine->core.Relabel(num_speakers); });
}

ASR_API int asr_engine_export(AsrEngine* engine, const char* format, char* out, int32_t out_len) {
  if (!engine || !format) return -1;
  return Guarded(engine, -1, [&]() -> int {
    std::string text;
    if (!engine->core.ExportTranscript(format, &text)) return -1;
    return CopyOut(text, out, out_len);
  });
}

ASR_API void asr_engine_transcript_clear(AsrEngine* engine) {
  if (engine && !RejectInCallback(engine)) {
    Guarded(engine, 0, [&] {
      engine->core.ClearTranscript();
      return 0;
    });
  }
}

ASR_API int asr_engine_drain(AsrEngine* engine) {
  if (!engine) {
    return -1;
  }
  if (RejectInCallback(engine)) return -1;
  return Guarded(engine, -1, [&] { return engine->core.Drain() ? 0 : -1; });
}

ASR_API double asr_engine_pending_sec(AsrEngine* engine) {
  if (!engine) {
    return 0.0;
  }
  return Guarded(engine, 0.0, [&] { return engine->core.PendingSeconds(); });
}

ASR_API int asr_engine_reset_diarization(AsrEngine* engine) {
  if (!engine) {
    return -1;
  }
  if (RejectInCallback(engine)) return -1;
  return Guarded(engine, -1, [&] { return engine->core.ResetDiarization() ? 0 : -1; });
}

ASR_API int asr_engine_reset(AsrEngine* engine) {
  if (!engine) {
    return -1;
  }
  if (RejectInCallback(engine)) return -1;
  return Guarded(engine, -1, [&] { return engine->core.Reset() ? 0 : -1; });
}

ASR_API int asr_engine_set_options(AsrEngine* engine, const char* options) {
  if (!engine) {
    return -1;
  }
  if (RejectInCallback(engine)) return -1;
  return Guarded(engine, -1, [&] { return engine->core.SetRuntimeOptions(options) ? 0 : -1; });
}

ASR_API int asr_engine_stats_json(const AsrEngine* engine, char* out, int32_t out_len) {
  if (!engine) {
    return -1;
  }
  return Guarded(const_cast<AsrEngine*>(engine), -1, [&]() -> int {
  const sherpa_embed_asr::EngineStats s = engine->core.StatsSnapshot();
  char buf[4096];
  std::snprintf(buf, sizeof(buf),
                "{\"audio_sec\":%.9g,\"asr_wall_sec\":%.9g,\"diarization_wall_sec\":%.9g,"
                "\"punctuation_wall_sec\":%.9g,\"segments\":%lld,"
                "\"embed_calls\":%lld,\"embed_cache_hits\":%lld,"
                "\"seg_calls\":%lld,\"seg_skips\":%lld,"
                "\"pool_workers\":%d,\"pool_wait_sec\":%.9g,"
                "\"correction_pending\":%lld,\"correction_applied\":%lld,"
                "\"correction_suggested\":%lld,\"correction_wall_sec\":%.9g,"
                "\"seibunka_normalized\":%lld,\"correction_cpu_sec\":%.9g,"
                "\"seibunka_active\":%d,\"correction_active\":%d,\"seibunka_scorer\":\"%s\","
                "\"correction_scorer\":\"%s\",\"session_terms\":%d,"
                "\"text_degraded\":%lld,\"text_latency_max_sec\":%.6g,\"text_latency_mean_sec\":%.6g,"
                "\"diarization_active\":%d,\"punct_model\":\"%s\","
                "\"audio_conditioning\":%d,\"audio_gain_db\":%.3g,\"audio_speech_dbfs\":%.4g,"
                "\"audio_noise_dbfs\":%.4g,\"audio_hum_hz\":%.3g,\"audio_clipped\":%lld,"
                "\"input_channels\":%d,\"input_mode_used\":\"%s\",\"input_level_diff_db\":%.3g,\"input_coherence\":%.3g,\"input_lag_ms\":%.3g,"
                "\"init_total_sec\":%.4g,\"init_asr_sec\":%.4g,\"init_diarization_sec\":%.4g,\"init_text_sec\":%.4g,"
                "\"continuous_time\":%d,\"stream_offset_sec\":%.6f,\"language_decodes\":%lld,\"head_restores\":%lld,\"input_repaired\":%lld,\"vad_zero_padded\":%lld,\"span_head_lost_sec\":%.3f,\"mix_cancelled_sec\":%.3f,\"session_audio_dropped\":%lld,\"pool_asr_threads\":%d,\"relabel_record_forced\":%lld,\"relabel_consensus_candidate_forced\":%lld,\"relabel_consensus_skipped\":%lld}",
                s.audio_sec_total, s.wall_sec_total, s.diarization_wall_sec, s.punctuation_wall_sec,
                static_cast<long long>(s.segment_count),
                static_cast<long long>(s.embed_calls),
                static_cast<long long>(s.embed_cache_hits),
                static_cast<long long>(s.seg_calls),
                static_cast<long long>(s.seg_skips), static_cast<int>(s.pool_workers), s.pool_wait_sec,
                static_cast<long long>(s.correction_pending), static_cast<long long>(s.correction_applied),
                static_cast<long long>(s.correction_suggested), s.correction_wall_sec,
                static_cast<long long>(s.seibunka_normalized), s.correction_cpu_sec,
                static_cast<int>(s.seibunka_active), static_cast<int>(s.correction_active),
                !s.seibunka_active ? "" : s.seibunka_ranker ? "ngram+ranker" : "ngram",
                !s.correction_active ? "" : "ngram", static_cast<int>(s.session_terms),
                static_cast<long long>(s.text_degraded), s.text_latency_max_sec, s.text_latency_mean_sec,
                static_cast<int>(s.diarization_active), s.punct_model ? s.punct_model : "",
                static_cast<int>(s.audio_conditioning), s.audio_gain_db, s.audio_speech_dbfs, s.audio_noise_dbfs,
                s.audio_hum_hz, static_cast<long long>(s.audio_clipped), static_cast<int>(s.input_channels),
                s.input_mode_used ? s.input_mode_used : "", s.input_level_diff_db, s.input_coherence, s.input_lag_ms, s.init_total_sec, s.init_asr_sec, s.init_diarization_sec, s.init_text_sec,
                static_cast<int>(s.continuous_time), s.stream_offset_sec, static_cast<long long>(s.language_decodes),
                static_cast<long long>(s.head_restores), static_cast<long long>(s.input_repaired),
                static_cast<long long>(s.vad_zero_padded), static_cast<double>(s.span_head_lost) / 16000.0,
                static_cast<double>(s.mix_cancelled) / 16000.0,
                static_cast<long long>(s.session_audio_dropped), static_cast<int>(s.pool_asr_threads),
                static_cast<long long>(s.relabel_record_forced), static_cast<long long>(s.relabel_consensus_candidate_forced), static_cast<long long>(s.relabel_consensus_skipped));
  return CopyOut(buf, out, out_len);
  });
}

ASR_API int asr_engine_llm_session_json(const AsrEngine* engine, char* out, int32_t out_len) {
  if (!engine) {
    return -1;
  }
  return Guarded(const_cast<AsrEngine*>(engine), -1,
                 [&]() -> int { return CopyOut(engine->core.LlmSessionJson(), out, out_len); });
}

ASR_API const char* asr_engine_last_error(const AsrEngine* engine) {
  if (!engine) {
    return "null engine";
  }
  return engine->core.LastError();
}

ASR_API const char* asr_engine_provider_used(const AsrEngine* engine) {
  if (!engine) {
    return "";
  }
  return engine->core.Stats().provider_used.c_str();
}

ASR_API int asr_engine_fell_back_to_cpu(const AsrEngine* engine) {
  if (!engine) {
    return 0;
  }
  return engine->core.Stats().fell_back_to_cpu ? 1 : 0;
}

ASR_API double asr_engine_rtf(const AsrEngine* engine) {
  if (!engine) {
    return 0.0;
  }
  return Guarded(const_cast<AsrEngine*>(engine), 0.0, [&] {
    const sherpa_embed_asr::EngineStats s = engine->core.StatsSnapshot();
    return s.audio_sec_total <= 0.0 ? 0.0 : s.wall_sec_total / s.audio_sec_total;
  });
}

ASR_API int64_t asr_engine_segment_count(const AsrEngine* engine) {
  if (!engine) {
    return 0;
  }
  return Guarded(const_cast<AsrEngine*>(engine), static_cast<int64_t>(0),
                 [&] { return engine->core.StatsSnapshot().segment_count; });
}

/* Built-in online clustering (an embedding model is optional: without it a
 * band-energy fingerprint is used), so always available. Declared in
 * asr_c_api.h but lost in the Phase 14 port: C# DiarizationAvailable threw
 * EntryPointNotFoundException. */
ASR_API int asr_diarization_available(void) { return 1; }

ASR_API void asr_diarization_set_soft_cap(AsrEngine* engine,
                                          int32_t max_prototypes) {
  if (!engine || RejectInCallback(engine)) {
    return;
  }
  Guarded(engine, 0, [&] {
    engine->core.SetDiarizationSoftCap(max_prototypes);
    return 0;
  });
}

ASR_API int32_t asr_diarization_speaker_count(const AsrEngine* engine) {
  if (!engine) {
    return 0;
  }
  return Guarded(const_cast<AsrEngine*>(engine), 0, [&] { return engine->core.DiarizationSpeakerCount(); });
}

ASR_API int asr_engine_voiceprint_available(const AsrEngine* engine) {
  if (!engine) return 0;
  return Guarded(const_cast<AsrEngine*>(engine), 0, [&] { return engine->core.VoiceprintAvailable() ? 1 : 0; });
}

ASR_API int asr_engine_label_speaker(AsrEngine* engine, double t0, double t1,
                                     const char* speaker_id,
                                     const char* display_name) {
  if (!engine || !speaker_id) return -1;
  if (RejectInCallback(engine)) return -1;
  return Guarded(engine, -1, [&]() -> int {
    return engine->core.LabelSpeaker(t0, t1, speaker_id, display_name);
  });
}

ASR_API int asr_engine_reject_speaker(AsrEngine* engine, double t0, double t1,
                                      const char* speaker_id) {
  if (!engine || !speaker_id) return -1;
  if (RejectInCallback(engine)) return -1;
  return Guarded(engine, -1, [&]() -> int {
    return engine->core.RejectSpeaker(t0, t1, speaker_id);
  });
}

ASR_API int asr_engine_unlabel_speaker(AsrEngine* engine, double t0, double t1) {
  if (!engine) return -1;
  if (RejectInCallback(engine)) return -1;
  return Guarded(engine, -1, [&]() -> int {
    return engine->core.UnlabelSpeaker(t0, t1);
  });
}

ASR_API int asr_engine_merge_speakers(AsrEngine* engine, const char* from_id, const char* into_id) {
  if (!engine) return -1;
  if (RejectInCallback(engine)) return -1;
  return Guarded(engine, -1, [&]() -> int { return engine->core.MergeSpeakers(from_id, into_id); });
}

ASR_API int asr_engine_label_requests_json(AsrEngine* engine, int32_t k, double min_sec, char* out, int32_t out_len) {
  if (!engine) return -1;
  if (RejectInCallback(engine)) return -1;
  return Guarded(engine, -1, [&]() -> int { return CopyOut(engine->core.LabelRequestsJson(k, min_sec), out, out_len); });
}

ASR_API int asr_engine_move_segment(AsrEngine* engine, double t0, double t1, const char* speaker_id,
                                    char* new_id, int32_t new_id_len) {
  if (!engine) return -1;
  if (RejectInCallback(engine)) return -1;
  return Guarded(engine, -1, [&]() -> int {
    std::string id;
    const int n = engine->core.MoveSegment(t0, t1, speaker_id, &id);
    if (n >= 0 && new_id && new_id_len > 0) CopyOut(id, new_id, new_id_len);
    return n;
  });
}

ASR_API int asr_engine_rename_speaker(AsrEngine* engine, const char* speaker_id, const char* display_name) {
  if (!engine) return -1;
  if (RejectInCallback(engine)) return -1;
  return Guarded(engine, -1, [&]() -> int { return engine->core.RenameSpeaker(speaker_id, display_name); });
}

ASR_API int asr_engine_speakers_json(const AsrEngine* engine, char* out, int32_t out_len) {
  if (!engine) return -1;
  return Guarded(const_cast<AsrEngine*>(engine), -1,
                 [&]() -> int { return CopyOut(engine->core.SpeakersJson(), out, out_len); });
}

ASR_API int asr_engine_set_hotwords(AsrEngine* engine, const char* terms) {
  if (!engine) return -1;
  if (RejectInCallback(engine)) return -1;
  return Guarded(engine, -1, [&]() -> int { return engine->core.SetHotwords(terms); });
}

ASR_API int asr_engine_homophones_json(AsrEngine* engine, char* out, int32_t out_len) {
  if (!engine) return -1;
  return Guarded(engine, -1, [&]() -> int { return CopyOut(engine->core.HomophonesJson(), out, out_len); });
}

ASR_API int asr_engine_choose_homophone(AsrEngine* engine, int64_t choice_id, const char* text) {
  if (!engine) return -1;
  if (RejectInCallback(engine)) return -1;
  return Guarded(engine, -1, [&]() -> int { return engine->core.ChooseHomophone(choice_id, text); });
}

ASR_API int asr_engine_homophone_evidence(AsrEngine* engine, char* out, int32_t out_len) {
  if (!engine) return -1;
  return Guarded(engine, -1, [&]() -> int { return CopyOut(engine->core.HomophoneEvidence(), out, out_len); });
}

ASR_API int asr_engine_add_homophone_evidence(AsrEngine* engine, const char* lines) {
  if (!engine) return -1;
  if (RejectInCallback(engine)) return -1;
  return Guarded(engine, -1, [&]() -> int { return engine->core.AddHomophoneEvidence(lines); });
}

ASR_API int asr_engine_edit_final(AsrEngine* engine, double t0, double t1, const char* text,
                                  int32_t learn_hotwords, char* added_json, int32_t added_len) {
  if (!engine) return -1;
  if (RejectInCallback(engine)) return -1;
  return Guarded(engine, -1, [&]() -> int {
    std::vector<std::string> added;
    const int n = engine->core.EditFinal(t0, t1, text, learn_hotwords != 0, &added);
    if (n >= 0 && added_json && added_len > 0) {
      std::string js = "[";
      for (size_t i = 0; i < added.size(); ++i) {
        js += i ? ",\"" : "\"";
        for (char c : added[i]) {
          if (c == '"' || c == '\\') js += '\\';
          js += c;
        }
        js += "\"";
      }
      CopyOut(js + "]", added_json, added_len);
    }
    return n;
  });
}

ASR_API int asr_engine_hotwords_json(const AsrEngine* engine, char* out, int32_t out_len) {
  if (!engine) return -1;
  return Guarded(const_cast<AsrEngine*>(engine), -1,
                 [&]() -> int { return CopyOut(engine->core.HotwordsJson(), out, out_len); });
}

ASR_API int asr_engine_voiceprint_suggest(AsrEngine* engine, int32_t k,
                                          char* out, int32_t out_len) {
  if (!engine) return -1;
  return Guarded(engine, -1, [&]() -> int {
    return CopyOut(engine->core.VoiceprintSuggestJson(k), out, out_len);
  });
}

ASR_API int asr_engine_voiceprint_save(AsrEngine* engine, const char* path) {
  if (!engine) return -1;
  if (RejectInCallback(engine)) return -1;
  return Guarded(engine, -1, [&] {
    return engine->core.SaveVoiceprint(path ? path : "") ? 0 : -1;
  });
}

ASR_API int asr_engine_voiceprint_delete(AsrEngine* engine, const char* speaker_id) {
  if (!engine || !speaker_id || !*speaker_id) return -1;
  if (RejectInCallback(engine)) return -1;
  return Guarded(engine, -1, [&] { return engine->core.DeleteVoiceprint(speaker_id) ? 0 : -1; });
}

ASR_API int asr_engine_voiceprint_reload(AsrEngine* engine) {
  if (!engine) return -1;
  if (RejectInCallback(engine)) return -1;
  return Guarded(engine, -1, [&] { return engine->core.ReloadVoiceprint() ? 0 : -1; });
}

ASR_API int asr_engine_voiceprint_profiles(const AsrEngine* engine, char* out,
                                           int32_t out_len) {
  if (!engine) return -1;
  return Guarded(const_cast<AsrEngine*>(engine), -1,
                 [&]() -> int { return CopyOut(engine->core.VoiceprintProfilesJson(), out, out_len); });
}

ASR_API int asr_engine_enroll_speaker(AsrEngine* engine, const float* samples,
                                      int32_t num_samples,
                                      const char* speaker_id,
                                      const char* display_name) {
  if (!engine || !speaker_id || !samples) return -1;
  if (RejectInCallback(engine)) return -1;
  return Guarded(engine, -1, [&]() -> int {
    return engine->core.EnrollSpeaker(samples, num_samples, speaker_id,
                                      display_name);
  });
}

/* retired (in-process polish): LLM-Context is the LLM channel. Kept for the
 * ABI; never enqueues. */
ASR_API int asr_polish_available(void) { return 0; }

ASR_API int asr_polish_request(AsrEngine*, AsrPolishLevel, const char*) { return -1; }

ASR_API int asr_seal_available(void) { return sherpa_embed_asr::SealAvailable() ? 1 : 0; }

ASR_API int asr_file_seal(const char* user_dir, const char* path, const void* data, int64_t n,
                          const char* passphrase, char* err, int32_t err_len) {
  using namespace sherpa_embed_asr;
  std::string e;
  ClearErrorCode();
  try {
    if (!path || !*path || n < 0 || (n > 0 && !data)) {
      e = "asr_file_seal: path / data required";
      NoteErrorCode(ASR_ERR_INVALID_ARGUMENT);
    } else {
      const std::string dir = user_dir ? user_dir : "";
      std::vector<ArchiveEntry> entries{
          {"data", n > 0 ? std::string(static_cast<const char*>(data), static_cast<size_t>(n)) : std::string()}};
      WipeEntriesOnExit wipe{&entries}; /* the plaintext copy, on every path */
      const SealKey key = ArchiveKey(dir, Pass(passphrase), "file");
      if (WriteArchive(UserPath(dir, path), kFileMagic, &entries, &key, &e)) return 0;
    }
  } catch (const std::exception& ex) {
    e = ex.what();
    NoteErrorCode(ASR_ERR_INTERNAL);
  } catch (...) {
    e = "asr_file_seal: unknown error";
    NoteErrorCode(ASR_ERR_INTERNAL);
  }
  CopyOut(e, err, err_len);
  return TakeErrorCode();
}

ASR_API int asr_file_unseal(const char* user_dir, const char* path, const char* passphrase, void** out,
                            int64_t* n, char* err, int32_t err_len) {
  using namespace sherpa_embed_asr;
  std::string e;
  ClearErrorCode();
  if (out) *out = nullptr;
  if (n) *n = 0;
  try {
    if (!path || !*path || !out || !n) {
      e = "asr_file_unseal: path / out required";
      NoteErrorCode(ASR_ERR_INVALID_ARGUMENT);
    } else {
      const std::string dir = user_dir ? user_dir : "";
      std::vector<ArchiveEntry> entries;
      if (ReadArchive(UserPath(dir, path), kFileMagic, ArchiveKey(dir, Pass(passphrase), "file"), 4ull << 30,
                      &entries, nullptr, &e)) {
        const ArchiveEntry* d = FindEntry(entries, "data");
        if (!d) {
          e = "asr_file_unseal: no data in " + std::string(path);
          NoteErrorCode(ASR_ERR_FORMAT);
        } else {
          void* buf = std::malloc(d->data.empty() ? 1 : d->data.size());
          if (!buf) {
            e = "asr_file_unseal: out of memory";
            NoteErrorCode(ASR_ERR_INTERNAL);
          } else {
            std::memcpy(buf, d->data.data(), d->data.size());
            *out = buf;
            *n = static_cast<int64_t>(d->data.size());
          }
        }
        for (auto& x : entries) WipeString(&x.data);
        if (*out) return 0;
      }
    }
  } catch (const std::exception& ex) {
    e = ex.what();
    NoteErrorCode(ASR_ERR_INTERNAL);
  } catch (...) {
    e = "asr_file_unseal: unknown error";
    NoteErrorCode(ASR_ERR_INTERNAL);
  }
  CopyOut(e, err, err_len);
  return TakeErrorCode();
}

ASR_API int32_t asr_engine_last_error_code(const AsrEngine* engine) {
  return engine ? engine->core.LastErrorCode() : ASR_ERR_INVALID_ARGUMENT;
}

ASR_API const char* asr_error_name(int32_t code) {
  switch (code) {
    case ASR_OK: return "ASR_OK";
    case ASR_ERR_FAILED: return "ASR_ERR_FAILED";
    case ASR_ERR_INVALID_ARGUMENT: return "ASR_ERR_INVALID_ARGUMENT";
    case ASR_ERR_NOT_READY: return "ASR_ERR_NOT_READY";
    case ASR_ERR_BUSY: return "ASR_ERR_BUSY";
    case ASR_ERR_NOT_FOUND: return "ASR_ERR_NOT_FOUND";
    case ASR_ERR_IO: return "ASR_ERR_IO";
    case ASR_ERR_FORMAT: return "ASR_ERR_FORMAT";
    case ASR_ERR_UNSUPPORTED: return "ASR_ERR_UNSUPPORTED";
    case ASR_ERR_CRYPTO_UNAVAILABLE: return "ASR_ERR_CRYPTO_UNAVAILABLE";
    case ASR_ERR_PASSPHRASE_REQUIRED: return "ASR_ERR_PASSPHRASE_REQUIRED";
    case ASR_ERR_ACCESS_DENIED: return "ASR_ERR_ACCESS_DENIED";
    case ASR_ERR_INTERNAL: return "ASR_ERR_INTERNAL";
    default: return "ASR_ERR_UNKNOWN";
  }
}

ASR_API void asr_buffer_free(void* p) { std::free(p); }

namespace {
int DecodeOut(bool ok, sherpa_embed_asr::DecodedAudio& d, const std::string& e, float** samples, int64_t* frames,
              int32_t* channels, int32_t* sample_rate, char* format, int32_t format_len, char* err, int32_t err_len) {
  using namespace sherpa_embed_asr;
  if (ok) {
    /* the decoded buffer itself goes to the host (no second copy); a
     * non-null pointer even for no samples, as before */
    if (d.samples.empty()) d.samples.reserve(1);
    *frames = d.channels > 0 ? static_cast<int64_t>(d.samples.size() / static_cast<size_t>(d.channels)) : 0;
    *samples = d.samples.release();
    *channels = d.channels;
    *sample_rate = d.sample_rate;
    CopyOut(d.format, format, format_len);
    CopyOut({}, err, err_len);
    return ASR_OK;
  }
  CopyOut(e, err, err_len);
  return TakeErrorCode();
}
}  // namespace

ASR_API int asr_audio_decode_file(const char* path, float** samples, int64_t* frames, int32_t* channels,
                                  int32_t* sample_rate, char* format, int32_t format_len, char* err, int32_t err_len) {
  using namespace sherpa_embed_asr;
  ClearErrorCode();
  if (!path || !*path || !samples || !frames || !channels || !sample_rate) {
    CopyOut("asr_audio_decode_file: path / outputs required", err, err_len);
    return ASR_ERR_INVALID_ARGUMENT;
  }
  *samples = nullptr;
  try {
    DecodedAudio d;
    std::string e;
    const bool ok = DecodeAudioFile(path, &d, &e);
    return DecodeOut(ok, d, e, samples, frames, channels, sample_rate, format, format_len, err, err_len);
  } catch (const std::exception& ex) {
    CopyOut(ex.what(), err, err_len);
    return ASR_ERR_INTERNAL;
  } catch (...) {
    CopyOut("asr_audio_decode_file: unknown error", err, err_len);
    return ASR_ERR_INTERNAL;
  }
}

ASR_API int asr_audio_decode_memory(const void* data, int64_t n, float** samples, int64_t* frames,
                                    int32_t* channels, int32_t* sample_rate, char* format, int32_t format_len,
                                    char* err, int32_t err_len) {
  using namespace sherpa_embed_asr;
  ClearErrorCode();
  if (!data || n <= 0 || !samples || !frames || !channels || !sample_rate) {
    CopyOut("asr_audio_decode_memory: data / outputs required", err, err_len);
    return ASR_ERR_INVALID_ARGUMENT;
  }
  *samples = nullptr;
  try {
    DecodedAudio d;
    std::string e;
    const bool ok = DecodeAudioMemory(data, static_cast<size_t>(n), &d, &e);
    return DecodeOut(ok, d, e, samples, frames, channels, sample_rate, format, format_len, err, err_len);
  } catch (const std::exception& ex) {
    CopyOut(ex.what(), err, err_len);
    return ASR_ERR_INTERNAL;
  } catch (...) {
    CopyOut("asr_audio_decode_memory: unknown error", err, err_len);
    return ASR_ERR_INTERNAL;
  }
}

struct AsrAudioReader {
  sherpa_embed_asr::AudioFileReader r;
};

ASR_API int asr_audio_reader_open(const char* path, AsrAudioReader** reader, int32_t* channels,
                                  int32_t* sample_rate, int64_t* frames, char* format, int32_t format_len,
                                  char* err, int32_t err_len) {
  using namespace sherpa_embed_asr;
  ClearErrorCode();
  /* every output is set, also on an error */
  if (reader) *reader = nullptr;
  if (channels) *channels = 0;
  if (sample_rate) *sample_rate = 0;
  if (frames) *frames = -1;
  if (format && format_len > 0) format[0] = '\0';
  if (err && err_len > 0) err[0] = '\0';
  if (!path || !*path || !reader || !channels || !sample_rate || !frames) {
    CopyOut("asr_audio_reader_open: path / outputs required", err, err_len);
    return ASR_ERR_INVALID_ARGUMENT;
  }
  try {
    auto h = std::make_unique<AsrAudioReader>();
    std::string e;
    if (!h->r.Open(path, &e)) {
      CopyOut(e, err, err_len);
      return TakeErrorCode();
    }
    *channels = h->r.channels();
    *sample_rate = h->r.sample_rate();
    *frames = h->r.frames();
    if (format && format_len > 0) CopyOut(h->r.format(), format, format_len);
    *reader = h.release();
    return ASR_OK;
  } catch (const std::bad_alloc&) {
    CopyOut("out of memory", err, err_len);
    return ASR_ERR_INTERNAL;
  } catch (const std::exception& ex) {
    CopyOut(ex.what(), err, err_len);
    return ASR_ERR_INTERNAL;
  } catch (...) {
    CopyOut("asr_audio_reader_open: unknown error", err, err_len);
    return ASR_ERR_INTERNAL;
  }
}

ASR_API int asr_audio_reader_read(AsrAudioReader* reader, float* buf, int64_t max_frames, int64_t* got,
                                  char* err, int32_t err_len) {
  using namespace sherpa_embed_asr;
  ClearErrorCode();
  if (got) *got = 0;
  if (err && err_len > 0) err[0] = '\0';
  if (!reader || !buf || max_frames <= 0 || !got) {
    CopyOut("asr_audio_reader_read: reader / buf / max_frames > 0 / got required", err, err_len);
    return ASR_ERR_INVALID_ARGUMENT;
  }
  try {
    std::string e;
    const int64_t n = reader->r.Read(buf, max_frames, &e);
    if (n < 0) {
      CopyOut(e, err, err_len);
      return TakeErrorCode();
    }
    *got = n;
    return ASR_OK;
  } catch (const std::exception& ex) { /* Read keeps its own failures: only a copy-out can land here */
    CopyOut(ex.what(), err, err_len);
    return ASR_ERR_INTERNAL;
  } catch (...) {
    CopyOut("asr_audio_reader_read: unknown error", err, err_len);
    return ASR_ERR_INTERNAL;
  }
}

ASR_API int asr_audio_reader_status(const AsrAudioReader* reader, int32_t* state, int64_t* frames_read,
                                    int64_t* silence_frames) {
  if (state) *state = -1;
  if (frames_read) *frames_read = 0;
  if (silence_frames) *silence_frames = 0;
  if (!reader) return ASR_ERR_INVALID_ARGUMENT;
  using S = sherpa_embed_asr::AudioFileReader::State;
  const S st = reader->r.state();
  if (state) *state = st == S::kReading ? ASR_AUDIO_READING : (st == S::kEnded ? ASR_AUDIO_ENDED : ASR_AUDIO_FAILED);
  if (frames_read) *frames_read = static_cast<int64_t>(reader->r.frames_read());
  if (silence_frames) *silence_frames = static_cast<int64_t>(reader->r.silence_frames());
  return ASR_OK;
}

ASR_API void asr_audio_reader_close(AsrAudioReader* reader) { delete reader; }

ASR_API int asr_user_dir(const char* user_dir, char* out, int32_t out_len) {
  try {
    return CopyOut(sherpa_embed_asr::UserDir(user_dir ? user_dir : ""), out, out_len);
  } catch (...) {
    return -1;
  }
}

ASR_API int asr_engine_export_settings(AsrEngine* engine, const char* path, int32_t flags) {
  return asr_engine_export_settings_ex(engine, path, flags, nullptr);
}

ASR_API int asr_engine_import_settings(AsrEngine* engine, const char* path, int32_t flags) {
  return asr_engine_import_settings_ex(engine, path, flags, nullptr);
}

ASR_API int asr_engine_export_settings_ex(AsrEngine* engine, const char* path, int32_t flags, const char* passphrase) {
  return StorageCall(engine, path, [&] { return engine->core.ExportSettingsPack(path, flags, Pass(passphrase)); });
}

ASR_API int asr_engine_import_settings_ex(AsrEngine* engine, const char* path, int32_t flags, const char* passphrase) {
  return StorageCall(engine, path, [&] { return engine->core.ImportSettingsPack(path, flags, Pass(passphrase)); });
}

ASR_API int asr_engine_export_session(AsrEngine* engine, const char* path, int32_t flags, const char* passphrase) {
  return StorageCall(engine, path, [&] { return engine->core.ExportSession(path, flags, Pass(passphrase)); });
}

ASR_API int asr_engine_import_session(AsrEngine* engine, const char* path, int32_t flags, const char* passphrase) {
  return StorageCall(engine, path, [&] { return engine->core.ImportSession(path, flags, Pass(passphrase)); });
}

ASR_API int asr_engine_save_session_audio(AsrEngine* engine, const char* path) {
  return StorageCall(engine, path, [&] { return engine->core.SaveSessionAudio(path); });
}

}  /* extern "C" */

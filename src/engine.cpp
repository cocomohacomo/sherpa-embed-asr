/**
 * @file engine.cpp
 * @brief Silero VAD + JA Zipformer simulate-streaming core.
 *
 * OpenVINO is attempted first (product default); falls back to CPU ONNX.
 */
#include "asr_sherpa_lfm/engine.hpp"

#ifndef ASR_SHERPA_LFM_HAS_SHERPA
#define ASR_SHERPA_LFM_HAS_SHERPA 0
#endif

#include <chrono>
#include <cstring>
#include <fstream>
#include <sstream>
#include <utility>

#if ASR_SHERPA_LFM_HAS_SHERPA
#include "sherpa-onnx/c-api/c-api.h"
#endif

namespace asr_sherpa_lfm {
namespace {

constexpr int32_t kSampleRate = 16000;
constexpr int32_t kVadWindow = 512;
constexpr const char* kVersion = "0.2.0-phase2";
constexpr const char* kDefaultProvider =
    "openvino:configs/openvino-cpu.config";

std::string JoinPath(const std::string& dir, const std::string& name) {
  if (dir.empty()) {
    return name;
  }
  if (dir.back() == '/' || dir.back() == '\\') {
    return dir + name;
  }
#if defined(_WIN32)
  return dir + "\\" + name;
#else
  return dir + "/" + name;
#endif
}

bool FileExists(const std::string& path) {
  std::ifstream ifs(path.c_str());
  return ifs.good();
}

#if ASR_SHERPA_LFM_HAS_SHERPA
std::string ProviderBase(const std::string& provider) {
  const auto pos = provider.find(':');
  if (pos == std::string::npos) {
    return provider;
  }
  return provider.substr(0, pos);
}
#endif

}  // namespace

struct Engine::Impl {
#if ASR_SHERPA_LFM_HAS_SHERPA
  const SherpaOnnxVoiceActivityDetector* vad = nullptr;
  const SherpaOnnxOfflineRecognizer* recognizer = nullptr;
#endif
  AsrConfig config{};
  std::string model_dir;
  std::string vad_path;
  std::string encoder;
  std::string decoder;
  std::string joiner;
  std::string tokens;
  std::string provider;
  std::string provider_used;

  std::vector<float> buffer;
  int32_t offset = 0;
  bool speech_started = false;
  double speech_t0 = 0.0;
  double stream_time_sec = 0.0;
  std::chrono::steady_clock::time_point partial_clock{};
  float rtf_warn = 1.2f;
};

Engine::~Engine() {
  if (polish_) {
    polish_->Shutdown();
    polish_.reset();
  }
#if ASR_SHERPA_LFM_HAS_SHERPA
  if (impl_) {
    if (impl_->vad) {
      SherpaOnnxDestroyVoiceActivityDetector(impl_->vad);
      impl_->vad = nullptr;
    }
    if (impl_->recognizer) {
      SherpaOnnxDestroyOfflineRecognizer(impl_->recognizer);
      impl_->recognizer = nullptr;
    }
  }
#endif
}

void Engine::Emit(const AsrEvent& event) {
  std::lock_guard<std::mutex> lock(emit_mu_);
  if (callback_) {
    callback_(&event, user_data_);
  }
}

double Engine::Rtf() const {
  if (stats_.audio_sec_total <= 0.0) {
    return 0.0;
  }
  return stats_.wall_sec_total / stats_.audio_sec_total;
}

void Engine::SetCallback(AsrEventCallback callback, void* user_data) {
  callback_ = callback;
  user_data_ = user_data;
}

bool Engine::Init(const AsrConfig& config) {
  impl_ = std::make_unique<Impl>();
  impl_->config = config;

  impl_->model_dir =
      config.model_dir ? config.model_dir
                       : "models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01";
  impl_->vad_path =
      config.vad_model_path ? config.vad_model_path
                            : "models/silero_vad.int8.onnx";
  impl_->encoder =
      config.encoder_path
          ? config.encoder_path
          : JoinPath(impl_->model_dir, "encoder-epoch-99-avg-1.int8.onnx");
  impl_->decoder =
      config.decoder_path
          ? config.decoder_path
          : JoinPath(impl_->model_dir, "decoder-epoch-99-avg-1.onnx");
  impl_->joiner =
      config.joiner_path
          ? config.joiner_path
          : JoinPath(impl_->model_dir, "joiner-epoch-99-avg-1.int8.onnx");
  impl_->tokens =
      config.tokens_path ? config.tokens_path
                         : JoinPath(impl_->model_dir, "tokens.txt");
  impl_->provider =
      (config.provider && config.provider[0] != '\0') ? config.provider
                                                      : kDefaultProvider;
  impl_->rtf_warn =
      config.rtf_warn_threshold > 0.f ? config.rtf_warn_threshold : 1.2f;

  if (!FileExists(impl_->vad_path)) {
    last_error_ = "VAD model not found: " + impl_->vad_path;
    return false;
  }
  if (!FileExists(impl_->encoder) || !FileExists(impl_->decoder) ||
      !FileExists(impl_->joiner) || !FileExists(impl_->tokens)) {
    last_error_ =
        "ASR model files missing under " + impl_->model_dir +
        " (run scripts/fetch_models.sh or scripts/windows/fetch_models.ps1)";
    return false;
  }

  if (config.enable_diarization) {
    DiarizationOptions dopt;
    dopt.max_speakers = config.max_speakers; /* 0 = unbounded */
    dopt.sample_rate = kSampleRate;
    diarizer_ = std::make_unique<OnlineSpeakerClusterer>(dopt);
  } else {
    diarizer_.reset();
  }

#if !ASR_SHERPA_LFM_HAS_SHERPA
  last_error_ =
      "Built without sherpa-onnx (ASR_SHERPA_LFM_HAS_SHERPA=0). "
      "Install sherpa-onnx C API and rebuild, or use the Python harness.";
  return false;
#else
  auto try_create = [&](const std::string& provider,
                        bool* ok) -> bool {
    SherpaOnnxVadModelConfig vad_config;
    memset(&vad_config, 0, sizeof(vad_config));
    vad_config.silero_vad.model = impl_->vad_path.c_str();
    vad_config.silero_vad.threshold = 0.5f;
    vad_config.silero_vad.min_silence_duration = 0.1f;
    vad_config.silero_vad.min_speech_duration = 0.25f;
    vad_config.silero_vad.max_speech_duration =
        config.max_speech_sec > 0.f ? config.max_speech_sec : 20.f;
    vad_config.silero_vad.window_size = kVadWindow;
    vad_config.sample_rate = kSampleRate;
    vad_config.num_threads = 1;
    vad_config.debug = config.debug ? 1 : 0;
    vad_config.provider = "cpu";

    if (impl_->vad) {
      SherpaOnnxDestroyVoiceActivityDetector(impl_->vad);
      impl_->vad = nullptr;
    }
    impl_->vad = SherpaOnnxCreateVoiceActivityDetector(&vad_config, 20.0f);
    if (!impl_->vad) {
      last_error_ = "Failed to create Silero VAD";
      *ok = false;
      return false;
    }

    SherpaOnnxOfflineRecognizerConfig asr_config;
    memset(&asr_config, 0, sizeof(asr_config));
    asr_config.model_config.transducer.encoder = impl_->encoder.c_str();
    asr_config.model_config.transducer.decoder = impl_->decoder.c_str();
    asr_config.model_config.transducer.joiner = impl_->joiner.c_str();
    asr_config.model_config.tokens = impl_->tokens.c_str();
    asr_config.model_config.num_threads =
        config.num_threads_asr > 0 ? config.num_threads_asr : 2;
    asr_config.model_config.debug = config.debug ? 1 : 0;
    asr_config.model_config.provider = provider.c_str();
    asr_config.decoding_method = "greedy_search";

    if (impl_->recognizer) {
      SherpaOnnxDestroyOfflineRecognizer(impl_->recognizer);
      impl_->recognizer = nullptr;
    }
    impl_->recognizer = SherpaOnnxCreateOfflineRecognizer(&asr_config);
    if (!impl_->recognizer) {
      last_error_ = "Failed to create OfflineRecognizer with provider=" +
                    provider;
      *ok = false;
      return false;
    }
    *ok = true;
    return true;
  };

  bool ok = false;
  const std::string base = ProviderBase(impl_->provider);
  if (base == "openvino") {
    if (!try_create(impl_->provider, &ok) || !ok) {
      stats_.fell_back_to_cpu = true;
      if (!try_create("cpu", &ok) || !ok) {
        return false;
      }
      impl_->provider_used = "cpu";
      last_error_.clear();
    } else {
      impl_->provider_used = impl_->provider;
    }
  } else {
    if (!try_create(impl_->provider, &ok) || !ok) {
      return false;
    }
    impl_->provider_used = impl_->provider;
  }

  stats_.provider_used = impl_->provider_used;
  stats_.fell_back_to_cpu = stats_.fell_back_to_cpu;

  if (config.polish_level != ASR_POLISH_OFF && PolishAssetsAvailable()) {
    polish_ = std::make_unique<PolishRuntime>();
    if (!polish_->Init(this)) {
      polish_.reset();
    }
  }

  AsrEvent ready{};
  ready.type = ASR_EVENT_METRICS;
  ready.provider_used = impl_->provider_used.c_str();
  ready.fell_back_to_cpu = stats_.fell_back_to_cpu ? 1 : 0;
  ready.text = "engine_ready";
  ready.turn_index = -1;
  ready.speaker_count =
      diarizer_ ? diarizer_->SpeakerCount() : 0;
  Emit(ready);
  return true;
#endif
}

bool Engine::RequestPolish(AsrPolishLevel level,
                           const char* text,
                           double t0_sec,
                           double t1_sec) {
  if (!text || level == ASR_POLISH_OFF) {
    return false;
  }
  if (!polish_) {
    if (!PolishAssetsAvailable()) {
      return false;
    }
    polish_ = std::make_unique<PolishRuntime>();
    if (!polish_->Init(this)) {
      polish_.reset();
      return false;
    }
  }
  return polish_->Enqueue(level, text, t0_sec, t1_sec);
}

void Engine::EmitPolished(AsrPolishLevel level,
                          const std::string& text,
                          const std::string& /*original*/,
                          double t0_sec,
                          double t1_sec,
                          const std::string& error) {
  AsrEvent ev{};
  std::lock_guard<std::mutex> lock(emit_mu_);
  last_polish_text_ = error.empty() ? text : text;
  (void)level;
  ev.type = ASR_EVENT_POLISHED;
  ev.text = last_polish_text_.c_str();
  ev.t0_sec = t0_sec;
  ev.t1_sec = t1_sec;
  ev.turn_index = -1;
  if (callback_) {
    callback_(&ev, user_data_);
  }
}

void Engine::SetDiarizationSoftCap(int32_t max_prototypes) {
  if (!diarizer_) {
    DiarizationOptions dopt;
    dopt.sample_rate = kSampleRate;
    diarizer_ = std::make_unique<OnlineSpeakerClusterer>(dopt);
  }
  diarizer_->SetSoftCap(max_prototypes);
}

int32_t Engine::DiarizationSpeakerCount() const {
  return diarizer_ ? diarizer_->SpeakerCount() : 0;
}

void Engine::DecodeBuffer(const std::vector<float>& pcm,
                          double t0,
                          double t1,
                          bool is_final) {
  if (pcm.empty()) {
    return;
  }
#if !ASR_SHERPA_LFM_HAS_SHERPA
  (void)t0;
  (void)t1;
  (void)is_final;
  return;
#else
  const auto wall0 = std::chrono::steady_clock::now();
  const SherpaOnnxOfflineStream* stream =
      SherpaOnnxCreateOfflineStream(impl_->recognizer);
  SherpaOnnxAcceptWaveformOffline(stream, kSampleRate, pcm.data(),
                                  static_cast<int32_t>(pcm.size()));
  SherpaOnnxDecodeOfflineStream(impl_->recognizer, stream);
  const SherpaOnnxOfflineRecognizerResult* result =
      SherpaOnnxGetOfflineStreamResult(stream);
  const auto wall1 = std::chrono::steady_clock::now();

  const double audio_sec =
      static_cast<double>(pcm.size()) / static_cast<double>(kSampleRate);
  const double wall_sec =
      std::chrono::duration<double>(wall1 - wall0).count();
  const double rtf = audio_sec > 0.0 ? wall_sec / audio_sec : 0.0;

  stats_.audio_sec_total += audio_sec;
  stats_.wall_sec_total += wall_sec;
  stats_.last_rtf = rtf;
  if (is_final) {
    ++stats_.segment_count;
  }

  AsrEvent ev{};
  ev.type = is_final ? ASR_EVENT_FINAL : ASR_EVENT_PARTIAL;
  ev.text = (result && result->text) ? result->text : "";
  ev.t0_sec = t0;
  ev.t1_sec = t1;
  ev.rtf = rtf;
  ev.audio_sec = audio_sec;
  ev.wall_sec = wall_sec;
  ev.provider_used = impl_->provider_used.c_str();
  ev.fell_back_to_cpu = stats_.fell_back_to_cpu ? 1 : 0;
  ev.turn_index = -1;
  ev.speaker_count = DiarizationSpeakerCount();
  Emit(ev);

  if (is_final) {
    AsrEvent metrics{};
    metrics.type = ASR_EVENT_METRICS;
    metrics.rtf = Rtf();
    metrics.audio_sec = stats_.audio_sec_total;
    metrics.wall_sec = stats_.wall_sec_total;
    metrics.provider_used = impl_->provider_used.c_str();
    metrics.fell_back_to_cpu = stats_.fell_back_to_cpu ? 1 : 0;
    metrics.text = rtf > impl_->rtf_warn ? "rtf_warn" : "rtf_ok";
    metrics.turn_index = -1;
    metrics.speaker_count = DiarizationSpeakerCount();
    Emit(metrics);

    /* Unbounded online diarization (anonymous spk_N; soft_cap only). */
    if (impl_->config.enable_diarization) {
      if (!diarizer_) {
        DiarizationOptions dopt;
        dopt.max_speakers = impl_->config.max_speakers;
        dopt.sample_rate = kSampleRate;
        diarizer_ = std::make_unique<OnlineSpeakerClusterer>(dopt);
      }
      last_spk_id_ = diarizer_->Assign(
          pcm.data(), static_cast<int32_t>(pcm.size()), t0, t1);
      AsrEvent spk{};
      spk.type = ASR_EVENT_SPEAKER;
      spk.spk_id = last_spk_id_.c_str();
      spk.t0_sec = t0;
      spk.t1_sec = t1;
      spk.text = (result && result->text) ? result->text : "";
      spk.turn_index = -1;
      spk.speaker_count = diarizer_->SpeakerCount();
      Emit(spk);

      /* Suite-compatible turn lifecycle: opened then closed per final. */
      AsrEvent turn_open{};
      turn_open.type = ASR_EVENT_TURN;
      turn_open.text = "opened";
      turn_open.spk_id = last_spk_id_.c_str();
      turn_open.t0_sec = t0;
      turn_open.t1_sec = t1;
      turn_open.turn_index = static_cast<int32_t>(stats_.segment_count - 1);
      turn_open.speaker_count = diarizer_->SpeakerCount();
      Emit(turn_open);
      AsrEvent turn_close = turn_open;
      turn_close.text = "closed";
      Emit(turn_close);
    }
    /* LFM polish is async — enqueue only; finals already emitted above. */
    if (impl_->config.polish_level != ASR_POLISH_OFF && result &&
        result->text && result->text[0] != '\0') {
      RequestPolish(impl_->config.polish_level, result->text, t0, t1);
    }
  }

  SherpaOnnxDestroyOfflineRecognizerResult(result);
  SherpaOnnxDestroyOfflineStream(stream);
#endif
}

bool Engine::PushPcm(const float* samples, int32_t num_samples) {
  if (!impl_ || !samples || num_samples <= 0) {
    last_error_ = "PushPcm: invalid state or empty input";
    return false;
  }
#if !ASR_SHERPA_LFM_HAS_SHERPA
  last_error_ = "Built without sherpa-onnx";
  return false;
#else
  if (!impl_->vad || !impl_->recognizer) {
    last_error_ = "Engine not initialized";
    return false;
  }

  impl_->buffer.insert(impl_->buffer.end(), samples, samples + num_samples);
  impl_->stream_time_sec +=
      static_cast<double>(num_samples) / static_cast<double>(kSampleRate);

  for (; impl_->offset + kVadWindow <=
         static_cast<int32_t>(impl_->buffer.size());
       impl_->offset += kVadWindow) {
    SherpaOnnxVoiceActivityDetectorAcceptWaveform(
        impl_->vad, impl_->buffer.data() + impl_->offset, kVadWindow);
    if (!impl_->speech_started &&
        SherpaOnnxVoiceActivityDetectorDetected(impl_->vad)) {
      impl_->speech_started = true;
      impl_->speech_t0 =
          impl_->stream_time_sec -
          static_cast<double>(impl_->buffer.size() - impl_->offset) /
              static_cast<double>(kSampleRate);
      impl_->partial_clock = std::chrono::steady_clock::now();
    }
  }

  if (!impl_->speech_started) {
    const size_t keep = static_cast<size_t>(10 * kVadWindow);
    if (impl_->buffer.size() > keep) {
      const size_t drop = impl_->buffer.size() - keep;
      impl_->buffer.erase(impl_->buffer.begin(),
                          impl_->buffer.begin() +
                              static_cast<std::ptrdiff_t>(drop));
      impl_->offset = static_cast<int32_t>(
          impl_->offset > static_cast<int32_t>(drop)
              ? impl_->offset - static_cast<int32_t>(drop)
              : 0);
    }
  } else {
    const auto now = std::chrono::steady_clock::now();
    const double elapsed =
        std::chrono::duration<double>(now - impl_->partial_clock).count();
    if (elapsed > 0.2) {
      DecodeBuffer(impl_->buffer, impl_->speech_t0, impl_->stream_time_sec,
                   /*is_final=*/false);
      impl_->partial_clock = now;
    }
  }

  while (!SherpaOnnxVoiceActivityDetectorEmpty(impl_->vad)) {
    const SherpaOnnxSpeechSegment* seg =
        SherpaOnnxVoiceActivityDetectorFront(impl_->vad);
    std::vector<float> segment(seg->samples, seg->samples + seg->n);
    const double t0 =
        static_cast<double>(seg->start) / static_cast<double>(kSampleRate);
    const double t1 =
        t0 + static_cast<double>(seg->n) / static_cast<double>(kSampleRate);
    SherpaOnnxVoiceActivityDetectorPop(impl_->vad);
    DecodeBuffer(segment, t0, t1, /*is_final=*/true);
    impl_->buffer.clear();
    impl_->offset = 0;
    impl_->speech_started = false;
  }
  return true;
#endif
}

bool Engine::Flush() {
  if (!impl_) {
    return false;
  }
  if (impl_->speech_started && !impl_->buffer.empty()) {
    DecodeBuffer(impl_->buffer, impl_->speech_t0, impl_->stream_time_sec,
                 /*is_final=*/true);
  }
  return Reset();
}

bool Engine::Reset() {
  if (!impl_) {
    return false;
  }
  impl_->buffer.clear();
  impl_->offset = 0;
  impl_->speech_started = false;
#if ASR_SHERPA_LFM_HAS_SHERPA
  if (impl_->vad) {
    SherpaOnnxVoiceActivityDetectorReset(impl_->vad);
  }
#endif
  return true;
}

}  // namespace asr_sherpa_lfm

/* ---- C ABI ------------------------------------------------------------- */

using asr_sherpa_lfm::Engine;

struct AsrEngine {
  Engine core;
};

extern "C" {

ASR_API const char* asr_version(void) { return "0.5.0-phase5"; }

ASR_API void asr_config_init_defaults(AsrConfig* config) {
  if (!config) {
    return;
  }
  memset(config, 0, sizeof(*config));
  config->model_dir =
      "models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01";
  config->vad_model_path = "models/silero_vad.int8.onnx";
  config->provider = "openvino:configs/openvino-cpu.config";
  config->sample_rate = 16000;
  config->num_threads_asr = 2;
  config->enable_diarization = 0;
  config->max_speakers = 0;
  config->polish_level = ASR_POLISH_OFF;
  config->max_speech_sec = 20.f;
  config->rtf_warn_threshold = 1.2f;
  config->debug = 0;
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

ASR_API AsrEngine* asr_engine_create(const AsrConfig* config) {
  AsrConfig defaults;
  asr_config_init_defaults(&defaults);
  const AsrConfig* use = config ? config : &defaults;
  auto* engine = new AsrEngine();
  if (!engine->core.Init(*use)) {
    /* Keep object so caller can read last_error; still return non-null. */
  }
  return engine;
}

ASR_API void asr_engine_destroy(AsrEngine* engine) { delete engine; }

ASR_API void asr_engine_set_callback(AsrEngine* engine,
                                     AsrEventCallback callback,
                                     void* user_data) {
  if (!engine) {
    return;
  }
  engine->core.SetCallback(callback, user_data);
}

ASR_API int asr_engine_push_pcm(AsrEngine* engine,
                                const float* samples,
                                int32_t num_samples) {
  if (!engine) {
    return -1;
  }
  return engine->core.PushPcm(samples, num_samples) ? 0 : -1;
}

ASR_API int asr_engine_flush(AsrEngine* engine) {
  if (!engine) {
    return -1;
  }
  return engine->core.Flush() ? 0 : -1;
}

ASR_API int asr_engine_reset(AsrEngine* engine) {
  if (!engine) {
    return -1;
  }
  return engine->core.Reset() ? 0 : -1;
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
  return engine->core.Rtf();
}

ASR_API int64_t asr_engine_segment_count(const AsrEngine* engine) {
  if (!engine) {
    return 0;
  }
  return engine->core.Stats().segment_count;
}

ASR_API void asr_diarization_set_soft_cap(AsrEngine* engine,
                                          int32_t max_prototypes) {
  if (!engine) {
    return;
  }
  engine->core.SetDiarizationSoftCap(max_prototypes);
}

ASR_API int32_t asr_diarization_speaker_count(const AsrEngine* engine) {
  if (!engine) {
    return 0;
  }
  return engine->core.DiarizationSpeakerCount();
}

ASR_API int asr_polish_request(AsrEngine* engine,
                               AsrPolishLevel level,
                               const char* text) {
  if (!engine || !text || level == ASR_POLISH_OFF) {
    return -1;
  }
  return engine->core.RequestPolish(level, text, 0.0, 0.0) ? 0 : -1;
}

}  /* extern "C" */

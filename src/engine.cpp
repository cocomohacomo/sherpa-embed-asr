/**
 * @file engine.cpp
 * @brief Silero VAD + JA Zipformer simulate-streaming core (Engine).
 *        Options: engine_options.cpp; C ABI: c_api.cpp.
 *
 * OpenVINO is attempted first (product default); falls back to CPU ONNX.
 */
#include "sherpa_embed_asr/engine.hpp"
#include "path_util.hpp"
#include "sherpa_embed_asr/install_root.hpp"
#include "sherpa_embed_asr/config.hpp"
#include "engine_options.hpp"
#include "llm_context.hpp"
#include "sherpa_embed_asr/textpost.hpp"
#include "sherpa_embed_asr/voiceprint.hpp"

#ifndef SHERPA_EMBED_ASR_HAS_SHERPA
#define SHERPA_EMBED_ASR_HAS_SHERPA 0
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

#if SHERPA_EMBED_ASR_HAS_SHERPA
#include "sherpa-onnx/c-api/c-api.h"
#endif

namespace sherpa_embed_asr {
namespace {

constexpr int32_t kSampleRate = 16000;
constexpr int32_t kVadWindow = 512;
constexpr const char* kDefaultProvider = "cpu"; /* OpenVINO is opt-in */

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

/* Characters the short-text filter counts: python len(normalize_for_cer(t))
 * = NFKC, then without 、。「」『』・ whitespace , . ! ? ！ ？ … and - ー.
 * PlainChars keeps the long-vowel mark and hyphens, so 「アウェー」 was 4
 * here and 3 in python (dropped there, kept here). */
[[maybe_unused]] int32_t ShortTextLength(const std::string& text) {
  int32_t n = 0;
  for (char32_t c : PlainChars(text))
    if (c != U'ー' && c != U'ｰ' && c != U'-' && c != U'－') ++n;
  return n;
}

bool FileExists(const std::string& path) {
  std::ifstream ifs(FsPath(path));
  return ifs.good();
}

#if SHERPA_EMBED_ASR_HAS_SHERPA
std::string ProviderBase(const std::string& provider) {
  const auto pos = provider.find(':');
  if (pos == std::string::npos) {
    return provider;
  }
  return provider.substr(0, pos);
}
#endif

}  // namespace

namespace {

/* Absolute-index PCM ring (python pipeline.PcmRing). */
class PcmRingNative {
 public:
  void SetCapacity(int64_t cap) { cap_ = std::max<int64_t>(1, cap); }
  int64_t Start() const { return start_; }
  int64_t End() const { return start_ + static_cast<int64_t>(buf_.size()); }
  void Clear() {
    buf_.clear();
    start_ = 0;
  }
  void Append(const float* x, int32_t n) {
    buf_.insert(buf_.end(), x, x + n);
    if (static_cast<int64_t>(buf_.size()) > 2 * cap_) {
      const int64_t drop = static_cast<int64_t>(buf_.size()) - cap_;
      buf_.erase(buf_.begin(), buf_.begin() + static_cast<std::ptrdiff_t>(drop));
      start_ += drop;
    }
  }
  std::vector<float> Slice(int64_t a, int64_t b) const {
    const int64_t lo = std::max(a, start_) - start_;
    const int64_t hi = std::min(b, End()) - start_;
    if (hi <= lo) return {};
    return std::vector<float>(buf_.begin() + static_cast<std::ptrdiff_t>(lo),
                              buf_.begin() + static_cast<std::ptrdiff_t>(hi));
  }

 private:
  std::vector<float> buf_;
  int64_t start_ = 0;
  int64_t cap_ = 16000 * 23;
};

}  // namespace

struct Engine::Impl {
  /* AsrConfig strings read from config=<json> (config points into these) */
  std::map<std::string, std::string> owned_config;
#if SHERPA_EMBED_ASR_HAS_SHERPA
  const SherpaOnnxVoiceActivityDetector* vad = nullptr;
  const SherpaOnnxOfflineRecognizer* recognizer = nullptr;
#endif
  AsrConfig config{};
  EngineOptionsNative opt;
  std::string root, model_dir, vad_path, encoder, decoder, joiner, tokens, provider, provider_used;
  PcmRingNative ring;
  int64_t buffer_start = 0;
  int64_t vad_fed = 0;
  int64_t committed = 0;
  int64_t last_commit_try = 0;
  int64_t early_commits = 0;
  int64_t sentence_commits = 0;
  int64_t turn_commits = 0;
  int64_t last_turn_try = 0;
  int64_t turn_checked = 0;
  int64_t preroll_from = -1; /* pause start before the last turn cut */
  int64_t last_partial_sample = 0;
  double partial_cost = 0.0; /* wall of the last partial decode */
  /* latest partial decode: origin sample + (char, start sec) */
  int64_t partial_origin = -1;
  std::u32string partial_chars;
  std::vector<float> partial_times;
  bool speech_started = false;
  int64_t last_partial_start = -1; /* python _last_partial_start / _len */
  double last_partial_len = 0.0;
  /* Forced VAD cuts (python _limit_vad_segment / _vad_* fields). */
  int64_t vad_seg_from = -1;
  std::vector<int64_t> vad_cut_ends;
  bool vad_cut_watch = false;
  int64_t vad_cut_ended = -1;
  int64_t vad_last_cut = -1;
  int64_t continue_from = -1;
  int64_t vad_hard_cut = -1;
  double partial_t0 = 0.0;
  std::chrono::steady_clock::time_point partial_clock{};
  float rtf_warn = 1.2f;
  SpeakerTurnMergerNative merger;
  PunctModelNative punct;
  TermDictionaryNative dictionary;
  std::string hotwords;
};

Engine::Engine() = default;

Engine::~Engine() {
  StopWorker();
  if (polish_) {
    polish_->Shutdown();
    polish_.reset();
  }
#if SHERPA_EMBED_ASR_HAS_SHERPA
  if (impl_) {
    if (impl_->vad) SherpaOnnxDestroyVoiceActivityDetector(impl_->vad);
    if (impl_->recognizer) SherpaOnnxDestroyOfflineRecognizer(impl_->recognizer);
  }
#endif
}

namespace {
/* Engine whose event callback runs on this thread (re-entry guard). */
thread_local const Engine* tls_emitting = nullptr;
struct EmittingScope {
  const Engine* prev;
  explicit EmittingScope(const Engine* e) : prev(tls_emitting) { tls_emitting = e; }
  ~EmittingScope() { tls_emitting = prev; }
};
}  // namespace

bool Engine::InCallback() const { return tls_emitting == this; }

void Engine::Emit(const AsrEvent& event) {
  std::lock_guard<std::mutex> lock(emit_mu_);
  EmittingScope scope(this);
  if (callback_) callback_(&event, user_data_);
}

void Engine::SetLastError(std::string message) {
  std::lock_guard<std::mutex> lock(error_mu_);
  last_error_ = std::move(message);
}

const char* Engine::LastError() const {
  /* the host may read while another thread records an error: hand out a
   * copy owned by the calling thread */
  thread_local std::string copy;
  std::lock_guard<std::mutex> lock(error_mu_);
  copy = last_error_;
  return copy.c_str();
}

double Engine::Rtf() const {
  return stats_.audio_sec_total <= 0.0 ? 0.0 : stats_.wall_sec_total / stats_.audio_sec_total;
}

void Engine::SetCallback(AsrEventCallback callback, void* user_data) {
  std::lock_guard<std::mutex> lock(emit_mu_); /* the worker may be emitting */
  callback_ = callback;
  user_data_ = user_data;
}

bool Engine::Init(const AsrConfig& config_in, const char* options_in) {
  ready_ = false;
  init_warnings_.clear();
  impl_ = std::make_unique<Impl>();
  PreparedConfig prep;
  if (!PrepareConfig(config_in, options_in, &prep)) {
    SetLastError(prep.error);
    return false;
  }
  impl_->owned_config = std::move(prep.owned);
  impl_->config = prep.cfg;
  ApplyOwnedStrings(impl_->owned_config, &impl_->config);
  const AsrConfig& config = impl_->config;
  const char* options = prep.options.c_str();
  std::string unknown;
  ParseOptions(options, &impl_->opt, &unknown);
  async_ = impl_->opt.parallel_workers != 1;
  /* python _workers(): 0 = auto (cores - 1, at most 4) */
  pool_size_ = 0;
  if (async_) {
    int32_t n = impl_->opt.parallel_workers;
    if (n <= 0) {
      const int32_t cores = static_cast<int32_t>(std::thread::hardware_concurrency());
      n = std::max(1, std::min(4, (cores > 0 ? cores : 2) - 1));
    }
    pool_size_ = n;
  }
  stats_.pool_workers = pool_size_;
  /* Relative paths resolve against the install root, not the host cwd. */
  impl_->root = DiscoverInstallRoot(impl_->opt.root);
  auto R = [&](const std::string& p) { return ResolveUnder(impl_->root, p); };
  impl_->model_dir = R(config.model_dir ? config.model_dir : SchemaDefault("model_dir").c_str());
  impl_->vad_path = R(config.vad_model_path ? config.vad_model_path : SchemaDefault("vad_model_path").c_str());
  impl_->opt.embedding_model = R(impl_->opt.embedding_model);
  impl_->opt.segmentation_model = R(impl_->opt.segmentation_model);
  impl_->opt.dia.trunk_model = R(impl_->opt.dia.trunk_model);
  impl_->opt.dia.head_model = R(impl_->opt.dia.head_model);
  impl_->opt.punct_model = R(impl_->opt.punct_model);
  impl_->encoder = config.encoder_path ? R(config.encoder_path)
                                       : JoinPath(impl_->model_dir, SchemaDefault("encoder"));
  impl_->decoder = config.decoder_path ? R(config.decoder_path)
                                       : JoinPath(impl_->model_dir, SchemaDefault("decoder"));
  impl_->joiner = config.joiner_path ? R(config.joiner_path)
                                     : JoinPath(impl_->model_dir, SchemaDefault("joiner"));
  impl_->tokens = config.tokens_path ? R(config.tokens_path) : JoinPath(impl_->model_dir, SchemaDefault("tokens"));
  impl_->provider = (config.provider && config.provider[0] != '\0') ? config.provider : kDefaultProvider;
  impl_->rtf_warn = config.rtf_warn_threshold > 0.f ? config.rtf_warn_threshold : 1.2f;
  const float max_speech = config.max_speech_sec > 0.f ? config.max_speech_sec : 20.f;
  /* Longest open utterance: the VAD cut, or the forced early commit
   * (python _ring_capacity); max_speech_sec below it dropped the head. */
  double longest = max_speech;
  if (impl_->opt.early_commit_sec > 0.0 && impl_->opt.early_commit_force_factor > 0.0)
    longest = std::max(longest, impl_->opt.early_commit_force_factor * impl_->opt.early_commit_sec);
  impl_->ring.SetCapacity(static_cast<int64_t>(
      (longest + 2.0 * impl_->opt.speech_pad_sec + 2.0) * kSampleRate));
  impl_->merger = SpeakerTurnMergerNative(impl_->opt.turns);

  if (!FileExists(impl_->vad_path)) {
    SetLastError("VAD model not found: " + impl_->vad_path +
                  " (install root: " + (impl_->root.empty() ? std::string("cwd") : impl_->root) + ")");
    return false;
  }
  if (!FileExists(impl_->encoder) || !FileExists(impl_->decoder) || !FileExists(impl_->joiner) ||
      !FileExists(impl_->tokens)) {
    SetLastError("ASR model files missing under " + impl_->model_dir +
                  " (run scripts/fetch_models.sh or scripts/windows/fetch_models.ps1)");
    return false;
  }
  std::string warn;
  if (impl_->opt.punctuation == 2) {
    std::string perr;
    if (!impl_->punct.Load(impl_->opt.punct_model, &perr)) warn += "punct_model_missing: " + perr + "; ";
    impl_->punct.cut_end_threshold = impl_->opt.punct_cut_end_threshold;
    impl_->punct.loglinear_params.cut_end_threshold = impl_->opt.punct_cut_end_threshold;
  }
  if (!impl_->opt.dictionary.empty()) {
    std::string derr;
    if (!impl_->dictionary.Load(R(impl_->opt.dictionary), &derr)) {
      warn += "dictionary_failed: " + derr + "; ";
    } else if (impl_->opt.hotwords_score > 0.f) {
      impl_->hotwords = impl_->dictionary.Hotwords(LoadTokenChars(impl_->tokens), impl_->opt.hotwords_score);
    }
  }
  if (config.enable_diarization) {
    DiarizationOptions dopt = impl_->opt.dia;
    dopt.max_speakers = config.max_speakers;
    dopt.sample_rate = kSampleRate;
    dopt.embedding_model = impl_->opt.embedding_model;
    dopt.segmentation_model = impl_->opt.segmentation_model;
    VoiceprintOptions vp;
    vp.backend = impl_->opt.diarization_backend;
    vp.bundle = impl_->opt.voiceprint_bundle;
    vp.store = impl_->opt.voiceprint_store;
    vp.calibration = impl_->opt.voiceprint_calibration;
    vp.policy = impl_->opt.voiceprint_policy.empty() ? "strict"
                                                     : impl_->opt.voiceprint_policy;
    vp.pin_identified = impl_->opt.voiceprint_pin_identified;
    vp.link_unverified = impl_->opt.voiceprint_link_unverified;
    vp.create_store = impl_->opt.voiceprint_create_store;
    vp.promote_min_sec = impl_->opt.voiceprint_promote_min_sec;
    vp.promote_every_sec = impl_->opt.voiceprint_promote_every_sec;
    const char* oed_prof = std::getenv("OED_PROFILES");
    const bool have_files =
        !vp.bundle.empty() || !vp.store.empty() || (oed_prof && *oed_prof);
    if (VoiceprintBackendOn(vp.backend) && (have_files || vp.create_store)) {
      try {
        diarizer_ = std::make_unique<IdentifyingClusterer>(dopt, vp, &warn);
      } catch (const std::exception& exc) {
        warn += std::string("voiceprint_failed: ") + exc.what() + "; ";
        diarizer_ = std::make_unique<OnlineSpeakerClusterer>(dopt);
      }
    } else {
      diarizer_ = std::make_unique<OnlineSpeakerClusterer>(dopt);
    }
    diarizer_->SetDeferSoftCap(true); /* merge after retraction (FinalizeAudio) */
    diarizer_->LoadModels(&warn);
  } else {
    diarizer_.reset();
  }

#if !SHERPA_EMBED_ASR_HAS_SHERPA
  SetLastError("Built without sherpa-onnx (SHERPA_EMBED_ASR_HAS_SHERPA=0). "
                "Install sherpa-onnx C API and rebuild, or use the Python harness.");
  return false;
#else
  auto try_create = [&](const std::string& provider) -> bool {
    SherpaOnnxVadModelConfig vad_config;
    memset(&vad_config, 0, sizeof(vad_config));
    vad_config.silero_vad.model = impl_->vad_path.c_str();
    vad_config.silero_vad.threshold = impl_->opt.vad_threshold;
    vad_config.silero_vad.min_silence_duration = impl_->opt.vad_min_silence;
    vad_config.silero_vad.min_speech_duration = impl_->opt.vad_min_speech;
    vad_config.silero_vad.max_speech_duration = max_speech;
    vad_config.silero_vad.window_size = kVadWindow;
    vad_config.sample_rate = kSampleRate;
    vad_config.num_threads = 1;
    vad_config.debug = config.debug ? 1 : 0;
    vad_config.provider = "cpu";
    if (impl_->vad) SherpaOnnxDestroyVoiceActivityDetector(impl_->vad);
    impl_->vad = SherpaOnnxCreateVoiceActivityDetector(
        &vad_config, std::max(30.f, max_speech + 10.f));
    if (!impl_->vad) {
      SetLastError("Failed to create Silero VAD");
      return false;
    }
    SherpaOnnxOfflineRecognizerConfig asr_config;
    memset(&asr_config, 0, sizeof(asr_config));
    asr_config.model_config.transducer.encoder = impl_->encoder.c_str();
    asr_config.model_config.transducer.decoder = impl_->decoder.c_str();
    asr_config.model_config.transducer.joiner = impl_->joiner.c_str();
    asr_config.model_config.tokens = impl_->tokens.c_str();
    /* python: num_threads=1 when workers > 1 — N concurrent decodes with
     * spinning ORT threads would oversubscribe the cores
     * (docs/CPU_OVERSUBSCRIPTION.md) */
    const int32_t asr_threads = config.num_threads_asr > 0 ? config.num_threads_asr : 2;
    asr_config.model_config.num_threads =
        pool_size_ > 1 && impl_->opt.asr_pool_threads > 0 ? impl_->opt.asr_pool_threads : asr_threads;
    asr_config.model_config.debug = config.debug ? 1 : 0;
    asr_config.model_config.provider = provider.c_str();
    asr_config.decoding_method = impl_->hotwords.empty() ? "greedy_search" : "modified_beam_search";
    asr_config.max_active_paths = std::max<int32_t>(1, impl_->opt.max_active_paths);
    asr_config.hotwords_score = impl_->opt.hotwords_score;
    asr_config.feat_config.sample_rate = kSampleRate;
    asr_config.feat_config.feature_dim = 80;
    if (impl_->recognizer) SherpaOnnxDestroyOfflineRecognizer(impl_->recognizer);
    impl_->recognizer = SherpaOnnxCreateOfflineRecognizer(&asr_config);
    if (!impl_->recognizer) {
      SetLastError("Failed to create OfflineRecognizer with provider=" + provider);
      return false;
    }
    return true;
  };
  const std::string base = ProviderBase(impl_->provider);
  if (!try_create(impl_->provider)) {
    if (base != "openvino") return false;
    stats_.fell_back_to_cpu = true;
    if (!try_create("cpu")) return false;
    impl_->provider_used = "cpu";
    SetLastError({});
  } else {
    impl_->provider_used = impl_->provider;
  }
  stats_.provider_used = impl_->provider_used;
  {
    std::string msg;
    if (!unknown.empty()) msg = "unknown options ignored: " + unknown;
    if (!warn.empty()) msg += (msg.empty() ? "" : " | ") + warn;
    SetLastError(std::move(msg));
    init_warnings_ = warn;
  }

  if (config.polish_level != ASR_POLISH_OFF && PolishAssetsAvailable()) {
    std::lock_guard<std::mutex> lock(polish_mu_);
    polish_ = std::make_unique<PolishRuntime>();
    if (!polish_->Init(this, impl_->opt.polish_lazy_unload, impl_->opt.polish_idle_unload_sec)) polish_.reset();
  }
  ready_ = true;
  AsrEvent ready{};
  ready.type = ASR_EVENT_METRICS;
  ready.provider_used = impl_->provider_used.c_str();
  ready.fell_back_to_cpu = stats_.fell_back_to_cpu ? 1 : 0;
  ready.text = "engine_ready";
  ready.turn_index = -1;
  ready.speaker_count = diarizer_ ? diarizer_->SpeakerCount() : 0;
  ready.raw_text = warn.c_str();
  Emit(ready);
  return true;
#endif
}

bool Engine::RequestPolish(AsrPolishLevel level,
                           const char* text,
                           double t0_sec,
                           double t1_sec) {
  if (!text || level == ASR_POLISH_OFF || !impl_) {
    return false;
  }
  PolishRuntime* rt = nullptr;
  {
    /* host threads (asr_polish_request) and the finalization worker
     * (EmitFinal) may both create it on first use */
    std::lock_guard<std::mutex> lock(polish_mu_);
    if (!polish_) {
      if (!PolishAssetsAvailable()) {
        return false;
      }
      auto created = std::make_unique<PolishRuntime>();
      if (!created->Init(this, impl_->opt.polish_lazy_unload, impl_->opt.polish_idle_unload_sec)) {
        return false;
      }
      polish_ = std::move(created);
    }
    rt = polish_.get();
  }
  return rt->Enqueue(level, text, t0_sec, t1_sec);
}

void Engine::EmitPolished(AsrPolishLevel level,
                          const std::string& text,
                          const std::string& original,
                          double t0_sec,
                          double t1_sec,
                          const std::string& error) {
  (void)level;
  std::lock_guard<std::mutex> lock(emit_mu_);
  if (!callback_) return;
  EmittingScope scope(this);
  if (!error.empty()) {
    /* the POLISHED event below then carries the unchanged input */
    last_polish_error_ = "polish_failed: " + error;
    AsrEvent er{};
    er.type = ASR_EVENT_ERROR;
    er.text = last_polish_error_.c_str();
    er.raw_text = original.c_str();
    er.t0_sec = t0_sec;
    er.t1_sec = t1_sec;
    er.turn_index = -1;
    callback_(&er, user_data_);
  }
  last_polish_text_ = text;
  AsrEvent ev{};
  ev.type = ASR_EVENT_POLISHED;
  ev.text = last_polish_text_.c_str();
  ev.raw_text = original.c_str();
  ev.t0_sec = t0_sec;
  ev.t1_sec = t1_sec;
  ev.turn_index = -1;
  callback_(&ev, user_data_);
}

void Engine::SetDiarizationSoftCap(int32_t max_prototypes) {
  auto lock = WorkLock();
  if (!diarizer_) {
    DiarizationOptions dopt;
    dopt.sample_rate = kSampleRate;
    diarizer_ = std::make_unique<OnlineSpeakerClusterer>(dopt);
  }
  diarizer_->SetSoftCap(max_prototypes);
}

int32_t Engine::DiarizationSpeakerCount() const {
  std::unique_lock<std::recursive_mutex> lk(work_mu_, std::try_to_lock);
  if (lk.owns_lock()) return diarizer_ ? diarizer_->SpeakerCount() : 0;
  std::lock_guard<std::mutex> g(stats_mu_); /* the worker is inside a final */
  return speakers_pub_;
}

EngineStats Engine::StatsSnapshot() const {
  EngineStats out;
  {
    std::unique_lock<std::recursive_mutex> lk(work_mu_, std::try_to_lock);
    if (lk.owns_lock()) {
      out = stats_;
    } else {
      std::lock_guard<std::mutex> g(stats_mu_);
      out = published_;
    }
  }
  /* Diarizer counters are atomics written by the push thread (turn-cut
   * search) and the finalization worker: read them live, never via stats_. */
  if (diarizer_) {
    out.embed_calls = diarizer_->EmbedCalls();
    out.embed_cache_hits = diarizer_->EmbedCacheHits();
    out.seg_calls = diarizer_->SegCalls();
    out.seg_skips = diarizer_->SegSkips();
  }
  return out;
}

void Engine::PublishStats() {
  std::lock_guard<std::mutex> g(stats_mu_);
  published_ = stats_;
  speakers_pub_ = diarizer_ ? diarizer_->SpeakerCount() : 0;
}

std::string Engine::RunAsr(const float* audio, int32_t n, double* wall_sec,
                           std::vector<float>* char_times, std::vector<AsrToken>* tokens) {
  if (tokens) tokens->clear();
#if !SHERPA_EMBED_ASR_HAS_SHERPA
  (void)audio;
  (void)n;
  (void)char_times;
  *wall_sec = 0.0;
  return {};
#else
  /* Zipformer front-end rejects < ~7 fbank frames: pad with silence. */
  const int32_t min_len = static_cast<int32_t>(0.3 * kSampleRate);
  std::vector<float> padded;
  if (n < min_len) {
    padded.assign(audio, audio + n);
    padded.resize(static_cast<size_t>(min_len), 0.f);
    audio = padded.data();
    n = min_len;
  }
  const int32_t lead_n =
      static_cast<int32_t>(impl_->opt.asr_lead_pad_sec * kSampleRate + 0.5);
  const float lead_sec = static_cast<float>(lead_n) / static_cast<float>(kSampleRate);
  std::vector<float> lead_padded;
  if (lead_n > 0) {
    lead_padded.assign(static_cast<size_t>(lead_n), 0.f);
    lead_padded.insert(lead_padded.end(), audio, audio + n);
    audio = lead_padded.data();
    n += lead_n;
  }
  const auto w0 = std::chrono::steady_clock::now();
  const SherpaOnnxOfflineStream* stream =
      impl_->hotwords.empty()
          ? SherpaOnnxCreateOfflineStream(impl_->recognizer)
          : SherpaOnnxCreateOfflineStreamWithHotwords(impl_->recognizer, impl_->hotwords.c_str());
  if (!stream) throw std::runtime_error("sherpa-onnx: cannot create an offline stream");
  SherpaOnnxAcceptWaveformOffline(stream, kSampleRate, audio, n);
  SherpaOnnxDecodeOfflineStream(impl_->recognizer, stream);
  const SherpaOnnxOfflineRecognizerResult* r = SherpaOnnxGetOfflineStreamResult(stream);
  std::string text = (r && r->text) ? r->text : "";
  bool dropped = false;
#if defined(SHERPA_EMBED_ASR_HAS_YS_LOG_PROBS)
  if (r && r->ys_log_probs && r->count > 0 && impl_->opt.short_text_min_logprob < 0.0 &&
      ShortTextLength(text) <= impl_->opt.short_text_max_chars && ShortTextLength(text) > 0) {
    double sum = 0.0;
    for (int32_t i = 0; i < r->count; ++i) sum += r->ys_log_probs[i];
    if (sum / r->count < impl_->opt.short_text_min_logprob) {
      text.clear(); /* noise heard as a short word */
      dropped = true;
    }
  }
#endif
  if (char_times && !dropped && r && r->timestamps && r->tokens_arr) {
    std::vector<std::string> toks;
    std::vector<float> ts;
    for (int32_t i = 0; i < r->count; ++i) {
      toks.emplace_back(r->tokens_arr[i] ? r->tokens_arr[i] : "");
      ts.push_back(std::max(0.f, r->timestamps[i] - lead_sec));
    }
    *char_times = CharStartTimes(toks, ts);
  }
  /* python _run_asr_detail tokens: (token, start - lead, logprob) */
  if (tokens && !dropped && r && r->timestamps && r->tokens_arr) {
    const double lead = static_cast<double>(lead_n) / kSampleRate;
    for (int32_t i = 0; i < r->count; ++i) {
      AsrToken t;
      t.text = r->tokens_arr[i] ? r->tokens_arr[i] : "";
      t.t = std::max(0.0, static_cast<double>(r->timestamps[i]) - lead);
#if defined(SHERPA_EMBED_ASR_HAS_YS_LOG_PROBS)
      if (r->ys_log_probs) {
        t.has_logprob = true;
        t.logprob = r->ys_log_probs[i];
      }
#endif
      tokens->push_back(std::move(t));
    }
  }
  if (r) SherpaOnnxDestroyOfflineRecognizerResult(r);
  SherpaOnnxDestroyOfflineStream(stream);
  *wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
  return text;
#endif
}

void Engine::DecodePartial(const std::vector<float>& pcm, double t0, double t1, int64_t origin) {
  if (pcm.empty()) return;
  double wall = 0.0;
  std::vector<float> times;
  const std::string text = RunAsr(pcm.data(), static_cast<int32_t>(pcm.size()), &wall, &times);
  /* tokens for sentence commit (python _run_asr_tokens / _set_partial_tokens) */
  std::u32string chars = PlainChars(text);
  if (!times.empty() && chars.size() == times.size()) {
    impl_->partial_origin = origin;
    impl_->partial_chars = std::move(chars);
    impl_->partial_times = std::move(times);
  } else {
    impl_->partial_origin = -1;
  }
  impl_->partial_cost = wall;
  const double audio_sec = static_cast<double>(pcm.size()) / kSampleRate;
  const std::string shown = impl_->opt.numerals_digits ? ConvertNumerals(text) : text;
  AsrEvent ev{};
  ev.type = ASR_EVENT_PARTIAL;
  ev.text = shown.c_str();
  ev.t0_sec = t0;
  ev.t1_sec = t1;
  ev.audio_sec = audio_sec;
  ev.wall_sec = wall;
  ev.rtf = audio_sec > 0 ? wall / audio_sec : 0.0;
  ev.provider_used = impl_->provider_used.c_str();
  ev.turn_index = -1;
  Emit(ev);
}

void Engine::EmitTurns(const std::vector<TurnEventNative>& evs) {
  for (const auto& t : evs) {
    AsrEvent ev{};
    ev.type = ASR_EVENT_TURN;
    ev.text = t.kind.c_str();
    ev.raw_text = t.turn.text.c_str();
    ev.spk_id = t.turn.speaker.c_str();
    ev.t0_sec = ev.speech_t0_sec = t.turn.start;
    ev.t1_sec = ev.speech_t1_sec = t.turn.end;
    ev.turn_index = t.index;
    ev.overlapped = t.turn.overlapped ? 1 : 0;
    ev.backchannel = t.turn.backchannel ? 1 : 0;
    ev.speaker_count = DiarizationSpeakerCount();
    Emit(ev);
  }
}

void Engine::EmitFinal(const float* audio, int32_t n, double t0, double t1, double speech_t0,
                       double speech_t1, const std::string& spk,
                       const std::vector<OverlapRange>& overlaps, double base_t0,
                       int32_t speaker_count, const Decoded* pre, bool cut_end) {
  double wall = 0.0;
  std::vector<float> times;
  std::string raw;
  const bool llm = impl_->opt.llm_context;
  std::vector<AsrToken> own_tokens;
  const std::vector<AsrToken>* tokens = &own_tokens;
  if (pre) {
    raw = pre->text;
    times = pre->times;
    wall = pre->wall;
    tokens = &pre->tokens;
  } else {
    raw = RunAsr(audio, n, &wall, &times, llm ? &own_tokens : nullptr);
  }
  std::string text;
  /* Same order as python _postprocess_text. */
  const TermDictionaryNative& dict = impl_->dictionary;
  std::vector<DictEdit> edits;
  std::vector<DictEdit>* ed = llm ? &edits : nullptr;
  const auto punct_t0 = std::chrono::steady_clock::now();
  if (impl_->opt.punctuation == 2 && impl_->punct.Loaded()) text = dict.Apply(impl_->punct.Punctuate(raw, times, cut_end), ed);
  else if (impl_->opt.punctuation >= 1 && !cut_end) text = PunctuateRule(dict.Apply(raw, ed));
  else text = dict.Apply(TrimAscii(raw), ed);
  if (impl_->opt.punctuation >= 1)
    stats_.punctuation_wall_sec +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - punct_t0).count();
  if (impl_->opt.numerals_digits) text = ConvertNumerals(text);
  const double audio_sec = static_cast<double>(n) / kSampleRate;
  stats_.audio_sec_total += audio_sec;
  stats_.wall_sec_total += wall;
  stats_.last_rtf = audio_sec > 0 ? wall / audio_sec : 0.0;
  /* python _emit_final: nothing heard (or noise dropped) → no empty final */
  if (TrimAscii(raw).empty()) return;
  ++stats_.segment_count;

  /* overlap ranges in absolute seconds, clipped to the speech span */
  std::vector<std::pair<double, double>> ov_t;
  std::vector<const OverlapRange*> ov_p;
  for (const auto& o : overlaps) {
    const double a = std::max(base_t0 + static_cast<double>(o.start) / kSampleRate, speech_t0);
    const double b = std::min(base_t0 + static_cast<double>(o.end) / kSampleRate, speech_t1);
    if (b > a) {
      ov_t.emplace_back(a, b);
      ov_p.push_back(&o);
    }
  }
  const double bc_sec = impl_->opt.turns.backchannel_seconds;
  const double sp = speech_t1 - speech_t0;
  const std::string stripped = TrimAscii(text);
  const bool bc = diarizer_ && sp <= 2.0 * bc_sec &&
                  ((!stripped.empty() && IsPureBackchannelText(stripped)) ||
                   (sp <= bc_sec && Utf8Length(stripped) <= 4));

  AsrEvent ev{};
  ev.type = ASR_EVENT_FINAL;
  ev.text = text.c_str();
  ev.raw_text = raw.c_str();
  ev.spk_id = diarizer_ ? spk.c_str() : nullptr;
  ev.t0_sec = t0;
  ev.t1_sec = t1;
  ev.speech_t0_sec = speech_t0;
  ev.speech_t1_sec = speech_t1;
  ev.rtf = stats_.last_rtf;
  ev.audio_sec = audio_sec;
  ev.wall_sec = wall;
  ev.provider_used = impl_->provider_used.c_str();
  ev.fell_back_to_cpu = stats_.fell_back_to_cpu ? 1 : 0;
  ev.turn_index = -1;
  ev.speaker_count = speaker_count;
  ev.overlapped = ov_t.empty() ? 0 : 1;
  ev.backchannel = bc ? 1 : 0;
  /* Phase 19: absolute char times (python _char_stamps) */
  std::vector<double> abs_times;
  TranscriptSegmentNative tseg;
  {
    const std::u32string plain = PlainChars(raw);
    if (!times.empty() && plain.size() == times.size()) {
      abs_times.reserve(times.size());
      for (size_t i = 0; i < times.size(); ++i) {
        abs_times.push_back(t0 + static_cast<double>(times[i]));
        tseg.chars.emplace_back(U32ToUtf8(plain.substr(i, 1)), abs_times.back());
      }
    }
  }
  ev.char_times = abs_times.empty() ? nullptr : abs_times.data();
  ev.char_count = static_cast<int32_t>(abs_times.size());
  FillIdentity(&ev, speech_t0, speech_t1, spk);
  tseg.start = speech_t0;
  tseg.end = speech_t1;
  tseg.text = text;
  tseg.speaker_live = diarizer_ ? spk : std::string();
  tseg.overlapped = !ov_t.empty();
  tseg.backchannel = bc;
  transcript_.AddFinal(std::move(tseg));
  Emit(ev);
  if (llm) {
    /* python _emit_llm_context: right after its final (same id) */
    LlmFinal f;
    f.id = ++llm_final_id_;
    f.t0 = t0;
    f.t1 = t1;
    f.speech_t0 = speech_t0;
    f.speech_t1 = speech_t1;
    f.speaker = diarizer_ ? &spk : nullptr;
    f.overlapped = !ov_t.empty();
    f.backchannel = bc;
    f.cut_end = cut_end;
    f.text = text;
    f.raw_text = raw;
    f.tokens = tokens;
    f.token_t0 = t0;
    f.low_logprob = impl_->opt.llm_low_logprob;
    f.edits = std::move(edits);
    f.punctuation = impl_->opt.punctuation == 2 ? "model" : (impl_->opt.punctuation == 1 ? "rule" : "off");
    f.numerals = impl_->opt.numerals_digits ? "digits" : "kanji";
    const std::string json = LlmContextJson(f);
    AsrEvent le{};
    le.type = ASR_EVENT_LLM_CONTEXT;
    le.text = json.c_str();
    le.t0_sec = t0;
    le.t1_sec = t1;
    le.speech_t0_sec = speech_t0;
    le.speech_t1_sec = speech_t1;
    le.spk_id = ev.spk_id;
    le.turn_index = -1;
    le.speaker_count = speaker_count;
    Emit(le);
  }

  if (diarizer_) {
    AsrEvent se = ev;
    se.type = ASR_EVENT_SPEAKER;
    se.t0_sec = speech_t0;
    se.t1_sec = speech_t1;
    se.raw_text = nullptr;
    Emit(se);
    for (size_t i = 0; i < ov_t.size(); ++i) {
      AsrEvent oe{};
      oe.type = ASR_EVENT_OVERLAP;
      oe.spk_id = ov_p[i]->speaker.c_str();
      oe.other_spk_id = spk.c_str();
      oe.t0_sec = oe.speech_t0_sec = ov_t[i].first;
      oe.t1_sec = oe.speech_t1_sec = ov_t[i].second;
      oe.backchannel = (ov_t[i].second - ov_t[i].first) <= bc_sec ? 1 : 0;
      oe.turn_index = -1;
      oe.speaker_count = speaker_count;
      Emit(oe);
    }
    SegmentNative seg{speech_t0, speech_t1, text, spk, !ov_t.empty(), bc};
    EmitTurns(impl_->merger.Add(seg));
  }
  if (impl_->config.polish_level != ASR_POLISH_OFF && !raw.empty())
    RequestPolish(impl_->config.polish_level, text.c_str(), t0, t1);

  AsrEvent m{};
  m.type = ASR_EVENT_METRICS;
  m.rtf = Rtf();
  m.audio_sec = stats_.audio_sec_total;
  m.wall_sec = stats_.wall_sec_total;
  m.provider_used = impl_->provider_used.c_str();
  m.fell_back_to_cpu = stats_.fell_back_to_cpu ? 1 : 0;
  m.text = Rtf() > impl_->rtf_warn ? "rtf_warn" : "rtf_ok";
  m.turn_index = -1;
  m.speaker_count = DiarizationSpeakerCount();
  Emit(m);
}

const Engine::Decoded& Engine::PreDecode::Wait() {
  std::unique_lock<std::mutex> lk(mu);
  cv.wait(lk, [&] { return done; });
  if (error) std::rethrow_exception(error);
  return whole;
}

void Engine::AsrPoolMain() {
  for (;;) {
    std::shared_ptr<PreDecode> p;
    {
      std::unique_lock<std::mutex> lk(q_mu_);
      asr_cv_.wait(lk, [&] { return stop_ || !asr_q_.empty(); });
      if (asr_q_.empty()) return; /* stop_ and nothing left */
      p = std::move(asr_q_.front());
      asr_q_.pop_front();
    }
    try {
      p->whole.text = RunAsr(p->audio->data(), static_cast<int32_t>(p->audio->size()), &p->whole.wall,
                             &p->whole.times, impl_->opt.llm_context ? &p->whole.tokens : nullptr);
    } catch (...) {
      p->error = std::current_exception();
    }
    {
      std::lock_guard<std::mutex> lk(p->mu);
      p->done = true;
    }
    p->cv.notify_all();
  }
}

void Engine::FinalizeAudio(const std::vector<float>& audio, double audio_t0, double speech_t0,
                           double speech_t1, bool cut_end, PreDecode* pre) {
  if (audio.empty()) return;
  const double sr = kSampleRate;
  const int32_t n = static_cast<int32_t>(audio.size());
  int32_t c0 = std::min(n, std::max(0, static_cast<int32_t>(std::lround((speech_t0 - audio_t0) * sr))));
  int32_t c1 = std::min(n, std::max(c0, static_cast<int32_t>(std::lround((speech_t1 - audio_t0) * sr))));
  if (c1 <= c0) {
    c0 = 0;
    c1 = n;
  }
  struct P {
    int32_t lo, hi, s_lo, s_hi;
    std::string spk;
    std::vector<OverlapRange> ovs;
  };
  std::vector<P> pieces;
  int32_t count = 0;
  std::vector<std::pair<std::string, int32_t>> created;
  /* Phase 21 P3: overlap whole-utterance ASR with LabelSegment when
   * asr_unit=segment (python jobs._ParallelFinalizer.segment_future). */
  Decoded whole;
  std::exception_ptr asr_err;
  std::thread asr_thread;
  /* With the ASR pool the decode is already running (pre). */
  const bool want_parallel =
      !pre && diarizer_ && impl_->opt.segment_decode && impl_->opt.diar_asr_parallel;
  if (want_parallel) {
    asr_thread = std::thread([this, &audio, n, &whole, &asr_err] {
      try {
        whole.text = RunAsr(audio.data(), n, &whole.wall, &whole.times,
                            impl_->opt.llm_context ? &whole.tokens : nullptr);
      } catch (...) {
        asr_err = std::current_exception();
      }
    });
  }
  if (diarizer_) {
    const double t_core = audio_t0 + c0 / sr;
    const auto dia_t0 = std::chrono::steady_clock::now();
    try {
      const auto labeled = diarizer_->LabelSegment(audio.data() + c0, c1 - c0, t_core);
      stats_.diarization_wall_sec +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() - dia_t0).count();
      count = diarizer_->SpeakerCount();
      created = diarizer_->CreatedSpeakers();
      for (size_t k = 0; k < labeled.size(); ++k) {
        const auto& p = labeled[k];
        int32_t sa = p.speech_start, sb = p.speech_end;
        if (sa < 0 || sb <= sa) {
          sa = p.start;
          sb = p.end;
        }
        P q;
        q.lo = k == 0 ? 0 : c0 + p.start;
        q.hi = k + 1 == labeled.size() ? n : c0 + p.end;
        q.s_lo = c0 + sa;
        q.s_hi = c0 + sb;
        q.spk = p.speaker;
        for (const auto& o : p.overlaps) q.ovs.push_back({c0 + o.start, c0 + o.end, o.speaker});
        pieces.push_back(std::move(q));
      }
    } catch (...) {
      if (asr_thread.joinable()) asr_thread.join();
      throw;
    }
  }
  if (asr_thread.joinable()) {
    asr_thread.join();
    if (asr_err) std::rethrow_exception(asr_err);
  }
  if (pre) { /* after the labeling: both ran at once */
    const auto w0 = std::chrono::steady_clock::now();
    whole = pre->Wait();
    stats_.pool_wait_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
  }
  const bool have_whole = pre || want_parallel;
  if (pieces.empty()) pieces.push_back({0, n, c0, c1, std::string(), {}});
  /* Phase 17 (python _split_segment): decode the utterance once and give
   * each piece the characters whose start time falls inside it. One piece
   * spans the job, so a decode of the whole job is its decode in either
   * asr_unit. */
  std::vector<Decoded> split;
  const bool use_whole = (impl_->opt.segment_decode || pieces.size() == 1) &&
                         (pieces.size() > 1 || have_whole);
  if (use_whole) {
    if (!have_whole) {
      whole.text = RunAsr(audio.data(), n, &whole.wall, &whole.times,
                          impl_->opt.llm_context ? &whole.tokens : nullptr);
    }
    if (pieces.size() == 1) {
      /* python: segment_future covers the one piece that spans the job. */
      split.push_back(whole);
    } else if (whole.text.empty() || !whole.times.empty()) {
      split.resize(pieces.size());
      std::vector<std::u32string> texts(pieces.size());
      size_t k = 0, ti = 0;
      for (char32_t ch : Utf8ToU32(whole.text)) {
        if (IsPunctOrSpace(ch)) {
          texts[k].push_back(ch);
          continue;
        }
        const double t = ti < whole.times.size() ? static_cast<double>(whole.times[ti]) : pieces.back().hi / sr;
        ++ti;
        while (k + 1 < pieces.size() && t + impl_->opt.asr_split_shift_sec >= pieces[k].hi / sr) ++k;
        texts[k].push_back(ch);
        split[k].times.push_back(static_cast<float>(t - pieces[k].lo / sr));
      }
      double total = 0.0;
      for (const auto& p : pieces) total += std::max(1, p.hi - p.lo);
      for (size_t i = 0; i < pieces.size(); ++i) {
        std::u32string& u = texts[i];
        size_t a = 0, b = u.size();
        while (a < b && (u[a] == ' ' || u[a] == '\t' || u[a] == '\n' || u[a] == '\r' || u[a] == 0x3000)) ++a;
        while (b > a && (u[b - 1] == ' ' || u[b - 1] == '\t' || u[b - 1] == '\n' || u[b - 1] == '\r' ||
                         u[b - 1] == 0x3000))
          --b;
        split[i].text = U32ToUtf8(u.substr(a, b - a));
        split[i].wall = whole.wall * std::max(1, pieces[i].hi - pieces[i].lo) / total;
      }
      /* tokens follow the characters' start-time rule (python _split_segment) */
      k = 0;
      for (const AsrToken& t : whole.tokens) {
        while (k + 1 < pieces.size() && t.t + impl_->opt.asr_split_shift_sec >= pieces[k].hi / sr) ++k;
        AsrToken u = t;
        u.t = t.t - pieces[k].lo / sr;
        split[k].tokens.push_back(std::move(u));
      }
    }
  }
  /* python _retract_textless_speakers: a speaker this job created whose
   * pieces all decode to nothing is undone before any event (decode the
   * pieces first; text-less pieces emit nothing anyway). */
  if (!created.empty()) {
    if (split.empty()) {
      split.resize(pieces.size());
      for (size_t i = 0; i < pieces.size(); ++i)
        split[i].text = RunAsr(audio.data() + pieces[i].lo, pieces[i].hi - pieces[i].lo, &split[i].wall,
                               &split[i].times, impl_->opt.llm_context ? &split[i].tokens : nullptr);
    }
    int32_t retracted = 0;
    std::vector<std::pair<std::string, int32_t>> movable = created;
    for (size_t c = created.size(); c-- > 0;) {
      const std::string spk = created[c].first;
      bool voiced = false, partner = false;
      for (size_t i = 0; i < pieces.size(); ++i) {
        if (pieces[i].spk == spk && !TrimAscii(split[i].text).empty()) voiced = true;
        for (const auto& o : pieces[i].ovs)
          if (o.speaker == spk) partner = true;
      }
      if (voiced || partner) continue;
      std::vector<std::pair<std::string, int32_t>> others;
      for (const auto& m : movable)
        if (m.first != spk) others.push_back(m);
      std::vector<std::pair<std::string, std::string>> renames;
      if (!diarizer_->Retract(spk, created[c].second, others, &renames)) continue;
      ++retracted;
      auto renamed = [&](const std::string& id) {
        for (const auto& r : renames)
          if (r.first == id) return r.second;
        return id;
      };
      movable.clear();
      for (const auto& m : others) movable.emplace_back(renamed(m.first), m.second);
      for (auto& q : pieces) {
        q.spk = renamed(q.spk);
        for (auto& o : q.ovs) o.speaker = renamed(o.speaker);
      }
    }
    count -= retracted;
  }
  if (diarizer_) {
    /* deferred soft-cap merge; counts were taken at labeling */
    diarizer_->EnforceSoftCapNow();
    count = std::max(0, std::min(count, diarizer_->SpeakerCount()));
  }
  /* Phase 19 (python _live_relabel): periodic re-clustering → live
   * prototypes, after the retraction (a rebuild makes them non-retractable) */
  std::vector<RelabelSegment> live;
  const bool relabeled = diarizer_ && diarizer_->MaybeLiveRelabel(audio_t0 + c1 / sr, &live);
  for (size_t i = 0; i < pieces.size(); ++i) {
    const auto& p = pieces[i];
    EmitFinal(audio.data() + p.lo, p.hi - p.lo, audio_t0 + p.lo / sr, audio_t0 + p.hi / sr,
              audio_t0 + p.s_lo / sr, audio_t0 + p.s_hi / sr, p.spk, p.ovs, audio_t0, count,
              split.empty() ? nullptr : &split[i], cut_end || i + 1 < pieces.size());
  }
  if (relabeled) EmitRelabel(live, false);
  PublishStats();
}

void Engine::FinalizeSpan(int64_t core_start, int64_t core_end, int64_t pad_start,
                          int64_t pad_end, const std::vector<float>* fallback, bool cut_end) {
  const double sr = kSampleRate;
  std::vector<float> audio = impl_->ring.Slice(pad_start, pad_end);
  if ((impl_->ring.Start() > core_start || audio.empty()) && fallback) {
    audio = *fallback;
    pad_start = core_start;
    core_end = core_start + static_cast<int64_t>(audio.size());
  } else {
    pad_start = std::max(pad_start, impl_->ring.Start());
  }
  const double speech_t1 = std::min(core_end, pad_start + static_cast<int64_t>(audio.size())) / sr;
  if (!async_) {
    auto lock = WorkLock();
    FinalizeAudio(audio, pad_start / sr, core_start / sr, speech_t1, cut_end);
    return;
  }
  if (audio.empty()) return;
  std::unique_lock<std::mutex> lk(q_mu_);
  if (!worker_.joinable()) {
    stop_ = false;
    worker_ = std::thread(&Engine::WorkerMain, this);
    for (int32_t i = 0; i < pool_size_; ++i) asr_pool_.emplace_back(&Engine::AsrPoolMain, this);
  }
  /* back-pressure (python max_pending = 32): bounded RAM, nothing dropped */
  q_cv_.wait(lk, [&] { return inflight_ < 32; });
  ++inflight_;
  inflight_samples_ += static_cast<int64_t>(audio.size());
  FinalJob job;
  job.audio = std::make_shared<const std::vector<float>>(std::move(audio));
  job.audio_t0 = pad_start / sr;
  job.speech_t0 = core_start / sr;
  job.speech_t1 = speech_t1;
  job.cut_end = cut_end;
  /* asr_unit=piece with diarization decodes per speaker piece: no whole decode */
  if (!asr_pool_.empty() && (impl_->opt.segment_decode || !diarizer_)) {
    job.pre = std::make_shared<PreDecode>();
    job.pre->audio = job.audio;
    asr_q_.push_back(job.pre);
    asr_cv_.notify_one();
  }
  jobs_.push_back(std::move(job));
  q_cv_.notify_all();
}

void Engine::WorkerMain() {
  for (;;) {
    FinalJob job;
    {
      std::unique_lock<std::mutex> lk(q_mu_);
      q_cv_.wait(lk, [&] { return stop_ || !jobs_.empty(); });
      if (jobs_.empty()) return; /* stop_ and nothing left */
      job = std::move(jobs_.front());
      jobs_.pop_front();
    }
    std::string err;
    try {
      auto lock = WorkLock();
      FinalizeAudio(*job.audio, job.audio_t0, job.speech_t0, job.speech_t1, job.cut_end, job.pre.get());
    } catch (const std::exception& e) {
      err = std::string("async finalization: ") + e.what();
    } catch (...) {
      err = "async finalization: unknown exception";
    }
    std::lock_guard<std::mutex> lk(q_mu_);
    if (!err.empty() && worker_error_.empty()) worker_error_ = err;
    --inflight_;
    inflight_samples_ -= static_cast<int64_t>(job.audio->size());
    q_cv_.notify_all();
  }
}

void Engine::StopWorker() {
  {
    std::lock_guard<std::mutex> lk(q_mu_);
    stop_ = true;
    q_cv_.notify_all();
    asr_cv_.notify_all();
  }
  if (worker_.joinable()) {
    if (worker_.get_id() == std::this_thread::get_id()) worker_.detach();
    else worker_.join();
  }
  /* the pool exits once its queue is empty (the worker waited for all of it) */
  for (auto& t : asr_pool_)
    if (t.joinable()) t.join();
  asr_pool_.clear();
}

bool Engine::WorkerFailed() {
  std::lock_guard<std::mutex> lk(q_mu_);
  if (worker_error_.empty()) return false;
  SetLastError(worker_error_);
  return true;
}

bool Engine::Drain() {
  if (!async_) return true;
  {
    std::unique_lock<std::mutex> lk(q_mu_);
    /* a host callback on the worker thread must not wait for itself */
    if (!(worker_.joinable() && worker_.get_id() == std::this_thread::get_id()))
      q_cv_.wait(lk, [&] { return inflight_ == 0; });
  }
  return !WorkerFailed();
}

double Engine::PendingSeconds() {
  std::lock_guard<std::mutex> lk(q_mu_);
  return static_cast<double>(inflight_samples_) / kSampleRate;
}

bool Engine::ResetDiarization() {
  if (!impl_) return false;
  const bool ok = Drain();
  auto lock = WorkLock();
  transcript_.Clear();
  if (diarizer_) diarizer_->Reset();
  impl_->merger.Clear();
  PublishStats();
  return ok;
}

void Engine::ClearTranscript() {
  auto lock = WorkLock();
  transcript_.Clear();
}

void Engine::MaybeEarlyCommit(int64_t end) {
  const double limit = impl_->opt.early_commit_sec;
  if (limit <= 0) return;
  const double sr = kSampleRate;
  const int64_t start = std::max(impl_->buffer_start, impl_->committed);
  if (end - start < static_cast<int64_t>(limit * sr)) return;
  if (end - impl_->last_commit_try < static_cast<int64_t>(0.25 * sr)) return;
  impl_->last_commit_try = end;
  const int64_t guard = static_cast<int64_t>(impl_->opt.early_commit_guard_sec * sr);
  const int64_t lo = start + static_cast<int64_t>(2.0 * sr);
  const int64_t hi = end - guard;
  if (hi - lo < static_cast<int64_t>(0.2 * sr)) return;
  const std::vector<float> audio = impl_->ring.Slice(lo, hi);
  const int32_t frame = static_cast<int32_t>(0.02 * sr);
  const int32_t nf = static_cast<int32_t>(audio.size()) / frame;
  if (nf < 8) return;
  std::vector<double> db(static_cast<size_t>(nf));
  for (int32_t f = 0; f < nf; ++f) {
    double s = 0.0;
    for (int32_t i = 0; i < frame; ++i) {
      const double x = audio[static_cast<size_t>(f) * frame + i];
      s += x * x;
    }
    db[static_cast<size_t>(f)] = 10.0 * std::log10(s / frame + 1e-10);
  }
  /* np.convolve(db, ones(w)/w, "same") */
  const int32_t w = std::max(1, static_cast<int32_t>(std::lround(0.12 / 0.02)));
  std::vector<double> sm(static_cast<size_t>(nf), 0.0);
  /* numpy "same" keeps full-conv indices [(w-1)/2, ...): frame i averages
   * db[i - (w-1-(w-1)/2) .. i + (w-1)/2]. */
  const int32_t off = (w - 1) - (w - 1) / 2;
  for (int32_t i = 0; i < nf; ++i) {
    double acc = 0.0;
    for (int32_t k = 0; k < w; ++k) {
      const int32_t j = i - off + k;
      if (j >= 0 && j < nf) acc += db[static_cast<size_t>(j)];
    }
    sm[static_cast<size_t>(i)] = acc / w;
  }
  const int32_t kmin = static_cast<int32_t>(std::min_element(sm.begin(), sm.end()) - sm.begin());
  std::vector<double> sorted = db;
  std::sort(sorted.begin(), sorted.end());
  /* numpy.percentile (linear interpolation) */
  auto pct = [&](double q) {
    const double ps = q * (nf - 1);
    const size_t i0 = static_cast<size_t>(std::floor(ps));
    const size_t i1 = std::min(sorted.size() - 1, i0 + 1);
    return sorted[i0] + (sorted[i1] - sorted[i0]) * (ps - static_cast<double>(i0));
  };
  const double p90 = pct(0.9);
  double depth = impl_->opt.early_commit_quiet_db;
  if (impl_->opt.early_commit_quiet_rel > 0)
    depth = std::min(depth, impl_->opt.early_commit_quiet_rel * (p90 - pct(0.05)));
  const bool quiet = sm[static_cast<size_t>(kmin)] < p90 - depth;
  const double factor = impl_->opt.early_commit_force_factor;
  const bool forced = factor > 0 && end - start >= static_cast<int64_t>(factor * limit * sr);
  if (!quiet && !forced) return;
  const int64_t cut = lo + static_cast<int64_t>(kmin) * frame + frame / 2;
  FinalizeSpan(start, cut, TakePreroll(start), cut, nullptr, true);
  impl_->committed = cut;
  impl_->buffer_start = cut;
  impl_->partial_t0 = cut / sr;
  ++impl_->early_commits;
}

int64_t Engine::TakePreroll(int64_t start) {
  const int64_t p = impl_->preroll_from;
  impl_->preroll_from = -1;
  return (p >= 0 && p <= start && start == impl_->committed) ? p : start;
}

void Engine::MaybeTurnCommit(int64_t end) {
  if (!impl_->opt.turn_commit || !diarizer_ || !diarizer_->EmbeddingLoaded()) return;
  const double sr = kSampleRate;
  const int64_t start = std::max(impl_->buffer_start, impl_->committed);
  const int64_t win = static_cast<int64_t>(impl_->opt.turn_commit_window_sec * sr);
  const int64_t guard = static_cast<int64_t>(impl_->opt.turn_commit_guard_sec * sr);
  if (end - start < 2 * win + guard) return;
  const double turn_iv = impl_->opt.turn_commit_interval_sec > 0
                             ? impl_->opt.turn_commit_interval_sec
                             : 0.25;
  if (end - impl_->last_turn_try < static_cast<int64_t>(turn_iv * sr)) return;
  impl_->last_turn_try = end;
  const std::vector<float> audio = impl_->ring.Slice(start, end);
  const int32_t n = static_cast<int32_t>(audio.size());
  int32_t checked = 0, p_lo = -1, p_hi = -1;
  const int64_t after = impl_->turn_checked - start;
  const int32_t cut = diarizer_->FindTurnCut(
      audio.data(), n, static_cast<int32_t>(win), static_cast<int32_t>(n - win - guard),
      static_cast<int32_t>(win), impl_->opt.turn_commit_threshold, impl_->opt.turn_commit_pause_sec,
      static_cast<int32_t>(std::max<int64_t>(after, std::numeric_limits<int32_t>::min())), start,
      &checked, &p_lo, &p_hi);
  impl_->turn_checked = start + checked;
  if (cut < 0) return;
  const int64_t abs_cut = start + cut;
  /* Head pads into the pause; the rest gets the pause as pre-roll. */
  FinalizeSpan(start, abs_cut, TakePreroll(start), std::max(abs_cut, start + p_hi), nullptr, true);
  impl_->preroll_from = std::min(abs_cut, start + p_lo);
  impl_->committed = abs_cut;
  impl_->buffer_start = abs_cut;
  impl_->partial_t0 = abs_cut / sr;
  impl_->partial_origin = -1;
  ++impl_->turn_commits;
}

void Engine::MaybeSentenceCommit(int64_t end) {
  if (!impl_->opt.sentence_commit || !impl_->punct.Loaded() || impl_->opt.punctuation != 2) return;
  if (impl_->partial_origin < 0 || impl_->partial_origin != impl_->buffer_start) return;
  const double sr = kSampleRate;
  const int64_t start = std::max(impl_->buffer_start, impl_->committed);
  if (end - start < static_cast<int64_t>(impl_->opt.sentence_commit_min_sec * sr)) return;
  const int64_t origin = impl_->partial_origin;
  const int64_t guard = static_cast<int64_t>(impl_->opt.sentence_commit_guard_sec * sr);
  const std::u32string& ch = impl_->partial_chars;
  const std::vector<float>& ts = impl_->partial_times;
  std::u32string text;
  int64_t best_lo = -1, best_hi = -1;
  for (size_t i = 0; i + 1 < ch.size(); ++i) {
    text.push_back(ch[i]);
    const double t_i = ts[i], t_n = ts[i + 1];
    if (t_n - t_i < impl_->opt.sentence_commit_gap_sec || text.size() < 4) continue;
    const int64_t lo = origin + static_cast<int64_t>((t_i + 0.10) * sr);
    const int64_t hi = origin + static_cast<int64_t>(t_n * sr);
    if (hi > end - guard || lo <= start) continue;
    int32_t evidence = 0;
    const double pe = impl_->punct.EndProb(text, &evidence);
    const double lo_p = std::log(std::max(pe, 1e-6) / std::max(1.0 - pe, 1e-6));
    if (evidence >= impl_->opt.sentence_commit_min_evidence && lo_p > impl_->opt.sentence_commit_logodds) {
      best_lo = lo;
      best_hi = hi;
    }
  }
  if (best_lo < 0) return;
  const std::vector<float> seg = impl_->ring.Slice(best_lo, best_hi);
  const int32_t frame = static_cast<int32_t>(0.02 * sr);
  int64_t cut = (best_lo + best_hi) / 2;
  if (static_cast<int32_t>(seg.size()) >= frame) {
    const int32_t nf = static_cast<int32_t>(seg.size()) / frame;
    int32_t kmin = 0;
    double emin = 0.0;
    for (int32_t f = 0; f < nf; ++f) {
      double s = 0.0;
      for (int32_t i = 0; i < frame; ++i) {
        const double x = seg[static_cast<size_t>(f) * frame + i];
        s += x * x;
      }
      if (f == 0 || s < emin) {
        emin = s;
        kmin = f;
      }
    }
    cut = best_lo + static_cast<int64_t>(kmin) * frame + frame / 2;
  }
  FinalizeSpan(start, cut, TakePreroll(start), cut, nullptr);
  impl_->committed = cut;
  impl_->buffer_start = cut;
  impl_->partial_t0 = cut / sr;
  impl_->partial_origin = -1;
  ++impl_->sentence_commits;
}

bool Engine::PushPcm(const float* samples, int32_t num_samples) {
  if (!impl_ || !samples || num_samples <= 0) {
    SetLastError("PushPcm: invalid state or empty input");
    return false;
  }
#if !SHERPA_EMBED_ASR_HAS_SHERPA
  SetLastError("Built without sherpa-onnx");
  return false;
#else
  if (!impl_->vad || !impl_->recognizer) {
    SetLastError("Engine not initialized");
    return false;
  }
  if (async_ && WorkerFailed()) return false; /* python: raised from submit() */
  const double sr = kSampleRate;
  impl_->ring.Append(samples, num_samples);
  const int64_t end = impl_->ring.End();
  while (impl_->vad_fed + kVadWindow <= end) {
    const std::vector<float> win = impl_->ring.Slice(impl_->vad_fed, impl_->vad_fed + kVadWindow);
    SherpaOnnxVoiceActivityDetectorAcceptWaveform(impl_->vad, win.data(), kVadWindow);
    const bool detected = SherpaOnnxVoiceActivityDetectorDetected(impl_->vad) != 0;
    if (!impl_->speech_started && detected) {
      impl_->speech_started = true;
      impl_->partial_t0 = impl_->vad_fed / sr;
      impl_->partial_clock = std::chrono::steady_clock::time_point{};
    }
    impl_->vad_fed += kVadWindow;
    LimitVadSegment(detected);
  }
  if (!impl_->speech_started) {
    const int64_t keep = std::max<int64_t>(10 * kVadWindow,
                                           static_cast<int64_t>((impl_->opt.speech_pad_sec + 0.5) * sr));
    impl_->buffer_start = std::max(impl_->buffer_start, end - keep);
  } else {
    MaybeEarlyCommit(end);
    MaybeTurnCommit(end);
  }
  if (impl_->speech_started && impl_->opt.emit_partials) {
    const auto now = std::chrono::steady_clock::now();
    const double interval = impl_->opt.partial_interval_sec;
    const double duty = impl_->opt.partial_max_duty;
    const double wait = (duty > 0.0 && duty < 1.0)
                            ? std::max(interval, impl_->partial_cost * (1.0 / duty - 1.0))
                            : interval;
    bool due = impl_->opt.partial_stream_clock
                   ? end - impl_->last_partial_sample >= static_cast<int64_t>(interval * sr)
                   : std::chrono::duration<double>(now - impl_->partial_clock).count() > wait;
    const double growth = impl_->opt.partial_growth;
    if (due && growth > 0.0 && impl_->last_partial_start == impl_->buffer_start)
      /* same open utterance: wait for geometric growth (python partial_growth) */
      due = static_cast<double>(end - impl_->buffer_start) >= (1.0 + growth) * impl_->last_partial_len;
    /* python submit_partial: partials are disposable, skipped while finals wait */
    if (due && async_ && PendingSeconds() > 0.0) due = false;
    if (due) {
      DecodePartial(impl_->ring.Slice(impl_->buffer_start, end), impl_->partial_t0, end / sr,
                    impl_->buffer_start);
      impl_->partial_clock = std::chrono::steady_clock::now(); /* after the decode */
      impl_->last_partial_sample = end;
      impl_->last_partial_start = impl_->buffer_start;
      impl_->last_partial_len = static_cast<double>(end - impl_->buffer_start);
    }
    MaybeSentenceCommit(end);
  }
  const int64_t pad = static_cast<int64_t>(impl_->opt.speech_pad_sec * sr);
  while (!SherpaOnnxVoiceActivityDetectorEmpty(impl_->vad)) {
    const SherpaOnnxSpeechSegment* seg = SherpaOnnxVoiceActivityDetectorFront(impl_->vad);
    std::vector<float> raw(seg->samples, seg->samples + seg->n);
    int64_t core_start = seg->start;
    const int64_t core_end = core_start + seg->n;
    SherpaOnnxDestroySpeechSegment(seg);
    SherpaOnnxVoiceActivityDetectorPop(impl_->vad);
    auto& cuts = impl_->vad_cut_ends;
    const auto hit = std::find(cuts.begin(), cuts.end(), core_end);
    const bool forced = hit != cuts.end();
    if (forced) {
      cuts.erase(hit);
      if (ContinuesAcrossVadCut()) {
        /* Not an utterance end: early commits keep finalizing it. */
        if (impl_->continue_from < 0) impl_->continue_from = core_start;
        continue;
      }
    }
    const std::vector<float>* fallback = &raw;
    if (impl_->continue_from >= 0) {
      /* Closes an utterance that began before a forced VAD cut (in the ring). */
      core_start = impl_->continue_from;
      fallback = nullptr;
      impl_->continue_from = -1;
    }
    int64_t pad_start = std::max<int64_t>(0, core_start - pad);
    int64_t pad_end = core_end + pad;
    if (core_start == impl_->vad_hard_cut) {
      pad_start = core_start; /* the other side of a hard cut: no overlap */
      impl_->vad_hard_cut = -1;
    }
    if (forced) {
      pad_end = core_end; /* hard cut (no early commit): no overlap either */
      impl_->vad_hard_cut = core_end;
    }
    if (impl_->committed > core_start) {
      const int64_t skip = std::min<int64_t>(static_cast<int64_t>(raw.size()), impl_->committed - core_start);
      raw.erase(raw.begin(), raw.begin() + static_cast<std::ptrdiff_t>(skip));
      core_start = impl_->committed;
      pad_start = TakePreroll(core_start);
    }
    impl_->preroll_from = -1;
    if (core_end > core_start) FinalizeSpan(core_start, core_end, pad_start, pad_end, fallback);
    impl_->buffer_start = impl_->ring.End();
    impl_->speech_started = false;
  }
  int64_t cut = -1;
  if (impl_->vad_cut_ended >= 0 && impl_->vad_cut_ends.empty()) {
    cut = impl_->vad_cut_ended;
    impl_->vad_cut_ended = -1;
  }
  if (cut >= 0 && impl_->continue_from >= 0) {
    /* Speech stopped right at a forced cut: close the open utterance. */
    int64_t start = impl_->continue_from;
    impl_->continue_from = -1;
    int64_t pad_start = std::max<int64_t>(0, start - pad);
    if (impl_->committed > start) {
      start = impl_->committed;
      pad_start = TakePreroll(start);
    }
    impl_->preroll_from = -1;
    if (cut > start) FinalizeSpan(start, cut, pad_start, cut + pad, nullptr);
    impl_->buffer_start = impl_->ring.End();
    impl_->speech_started = false;
  }
  return true;
#endif
}

bool Engine::ContinuesAcrossVadCut() const {
  return impl_->opt.early_commit_sec > 0.0 && impl_->opt.early_commit_force_factor > 0.0;
}

/* sherpa-onnx 2.x does not split long speech (past max_speech_duration it
 * only raises the threshold); its buffer, trimmed only at a segment end,
 * outgrew its capacity on ~10 % of ReazonSpeech segments and grows without
 * bound in endless speech-like noise. Flush at max_speech_sec; the next
 * window starts a new segment exactly at the cut. */
void Engine::LimitVadSegment(bool detected) {
#if SHERPA_EMBED_ASR_HAS_SHERPA
  if (impl_->vad_cut_watch) {
    impl_->vad_cut_watch = false;
    if (!detected) impl_->vad_cut_ended = impl_->vad_last_cut;
  }
  if (!detected) {
    impl_->vad_seg_from = -1;
    return;
  }
  if (impl_->vad_seg_from < 0) {
    impl_->vad_seg_from = impl_->vad_fed - kVadWindow;
    return;
  }
  const int64_t limit = static_cast<int64_t>(static_cast<double>(impl_->config.max_speech_sec) * kSampleRate);
  if (limit > 0 && impl_->vad_fed - impl_->vad_seg_from >= limit) {
    SherpaOnnxVoiceActivityDetectorFlush(impl_->vad);
    impl_->vad_cut_ends.push_back(impl_->vad_fed); /* a forced segment ends at the fed edge */
    impl_->vad_last_cut = impl_->vad_fed;
    impl_->vad_cut_watch = true;
    impl_->vad_seg_from = -1;
  }
#else
  (void)detected;
#endif
}

bool Engine::Flush() {
  if (!impl_) return false;
  const double sr = kSampleRate;
  const int64_t end = impl_->ring.End();
  if (impl_->speech_started && end > impl_->buffer_start) {
    const int64_t pad = static_cast<int64_t>(impl_->opt.speech_pad_sec * sr);
    const int64_t start = impl_->buffer_start;
    const int64_t pad_start = impl_->committed >= start ? start : std::max<int64_t>(0, start - pad);
    FinalizeSpan(start, end, std::max(pad_start, impl_->committed), end, nullptr);
  }
  const bool ok = Drain();
  if (diarizer_) {
    auto lock = WorkLock();
    EmitTurns(impl_->merger.CloseOpen());
    if (impl_->opt.relabel_on_flush) Relabel();
  }
  return Reset() && ok;
}

int32_t Engine::Relabel(int32_t num_speakers) {
  if (!diarizer_) return 0;
  Drain(); /* python relabel_speakers: after the queued finals */
  auto lock = WorkLock();
  const std::vector<RelabelSegment> segs = diarizer_->Relabel(num_speakers);
  EmitRelabel(segs, true);
  return static_cast<int32_t>(segs.size());
}

void Engine::FillIdentity(AsrEvent* ev, double t0, double t1,
                          const std::string& spk) {
  ev->speaker_status = nullptr;
  ev->speaker_assignment = nullptr;
  ev->speaker_name = nullptr;
  ev->speaker_confidence = 0.0;
  ev->speaker_candidates = nullptr;
  if (!diarizer_ || !diarizer_->VoiceprintEnabled()) return;
  const SpeakerIdentity id = diarizer_->SpeakerInfo(t0, t1, spk);
  ev_spk_status_ = id.status;
  ev_spk_assign_ = id.assignment;
  ev_spk_name_ = id.name;
  ev_spk_cands_ = id.candidates_json;
  if (!ev_spk_status_.empty()) ev->speaker_status = ev_spk_status_.c_str();
  if (!ev_spk_assign_.empty()) ev->speaker_assignment = ev_spk_assign_.c_str();
  if (!ev_spk_name_.empty()) ev->speaker_name = ev_spk_name_.c_str();
  ev->speaker_confidence = id.confidence;
  if (!ev_spk_cands_.empty()) ev->speaker_candidates = ev_spk_cands_.c_str();
}

bool Engine::VoiceprintAvailable() const {
  return diarizer_ && diarizer_->VoiceprintEnabled();
}

int32_t Engine::LabelSpeaker(double t0, double t1, const char* speaker_id,
                             const char* display_name) {
  if (!diarizer_) {
    SetLastError("diarization off");
    return -1;
  }
  Drain();
  auto lock = WorkLock();
  std::string err;
  const auto segs = diarizer_->LabelSpeaker(
      t0, t1, speaker_id ? speaker_id : "",
      display_name ? display_name : "", &err);
  if (!err.empty() && segs.empty()) {
    SetLastError(err);
    return -1;
  }
  EmitRelabel(segs, false);
  return static_cast<int32_t>(segs.size());
}

int32_t Engine::RejectSpeaker(double t0, double t1, const char* speaker_id) {
  if (!diarizer_) {
    SetLastError("diarization off");
    return -1;
  }
  Drain();
  auto lock = WorkLock();
  std::string err;
  const auto segs =
      diarizer_->RejectSpeaker(t0, t1, speaker_id ? speaker_id : "", &err);
  if (!err.empty() && segs.empty()) {
    SetLastError(err);
    return -1;
  }
  EmitRelabel(segs, false);
  return static_cast<int32_t>(segs.size());
}

int32_t Engine::UnlabelSpeaker(double t0, double t1) {
  if (!diarizer_) {
    SetLastError("diarization off");
    return -1;
  }
  Drain();
  auto lock = WorkLock();
  std::string err;
  const auto segs = diarizer_->UnlabelSpeaker(t0, t1, &err);
  if (!err.empty() && segs.empty()) {
    SetLastError(err);
    return -1;
  }
  EmitRelabel(segs, false);
  return static_cast<int32_t>(segs.size());
}

std::string Engine::VoiceprintSuggestJson(int32_t k) const {
  auto lock = WorkLock();
  return diarizer_ ? diarizer_->SuggestJson(k) : "[]";
}

bool Engine::SaveVoiceprint(const std::string& path) {
  if (!diarizer_) {
    SetLastError("diarization off");
    return false;
  }
  auto lock = WorkLock();
  std::string err;
  if (!diarizer_->SaveVoiceprint(path, &err)) {
    SetLastError(err.empty() ? "voiceprint save failed" : err);
    return false;
  }
  return true;
}

std::string Engine::VoiceprintProfilesJson() const {
  auto lock = WorkLock();
  return diarizer_ ? diarizer_->ProfilesJson() : "[]";
}

int32_t Engine::EnrollSpeaker(const float* samples, int32_t n,
                              const char* speaker_id,
                              const char* display_name) {
  if (!diarizer_) {
    SetLastError("diarization off");
    return -1;
  }
  auto lock = WorkLock();
  std::string err;
  const int32_t added = diarizer_->EnrollSpeaker(
      samples, n, speaker_id ? speaker_id : "",
      display_name ? display_name : "", &err);
  if (added < 0) {
    SetLastError(err.empty() ? "enroll failed" : err);
    return -1;
  }
  return added;
}

bool Engine::ExportTranscript(const std::string& fmt, std::string* out) const {
  auto lock = WorkLock();
  return transcript_.Export(fmt, out);
}

void Engine::EmitRelabel(const std::vector<RelabelSegment>& segs, bool final_batch) {
  if (segs.empty()) return;
  transcript_.SetRelabel(segs);
  const char* kind = final_batch ? "final" : "live";
  for (size_t i = 0; i < segs.size(); ++i) {
    AsrEvent ev{};
    ev.type = ASR_EVENT_RELABEL;
    ev.t0_sec = ev.speech_t0_sec = segs[i].t0;
    ev.t1_sec = ev.speech_t1_sec = segs[i].t1;
    ev.spk_id = segs[i].to.c_str();
    ev.other_spk_id = segs[i].from.c_str();
    ev.turn_index = static_cast<int32_t>(i);
    ev.speaker_count = static_cast<int32_t>(segs.size());
    ev.provider_used = impl_->provider_used.c_str();
    ev.text = kind;
    Emit(ev);
  }
}

bool Engine::SetRuntimeOptions(const char* options) {
  if (!impl_) return false;
  static const char* kAllowed[] = {"emit_partials", "partial_interval_sec", "partial_clock", "partial_max_duty",
                                   "partial_growth"};
  const std::string text = options ? options : "";
  size_t pos = 0;
  while (pos <= text.size()) {
    size_t end = text.find_first_of(";\n", pos);
    if (end == std::string::npos) end = text.size();
    const std::string item = TrimAscii(text.substr(pos, end - pos));
    pos = end + 1;
    if (item.empty()) continue;
    std::string key = TrimAscii(item.substr(0, item.find('=')));
    const std::string native = NativeOptionName(key);
    if (!native.empty()) key = native;
    bool ok = false;
    for (const char* k : kAllowed) ok = ok || key == k;
    if (!ok || item.find('=') == std::string::npos) {
      SetLastError("set_options: '" + key + "' cannot change at run time");
      return false;
    }
  }
  std::string unknown;
  ParseOptions(text.c_str(), &impl_->opt, &unknown);
  return true;
}

std::string Engine::LlmSessionJson() const {
  if (!impl_) return {};
  std::string name = impl_->model_dir;
  while (!name.empty() && (name.back() == '/' || name.back() == '\\')) name.pop_back();
  const size_t cut = name.find_last_of("/\\");
  if (cut != std::string::npos) name = name.substr(cut + 1);
  return sherpa_embed_asr::LlmSessionJson("ja", name, &impl_->dictionary, kSampleRate);
}

bool Engine::Reset() {
  if (!impl_) return false;
  Drain(); /* python reset: drain, or replace a failed back-end */
  {
    std::lock_guard<std::mutex> lk(q_mu_);
    worker_error_.clear();
  }
  auto lock = WorkLock();
  impl_->ring.Clear();
  impl_->buffer_start = 0;
  impl_->vad_fed = 0;
  impl_->vad_seg_from = -1;
  impl_->vad_cut_ends.clear();
  impl_->vad_cut_watch = false;
  impl_->vad_cut_ended = -1;
  impl_->vad_last_cut = -1;
  impl_->continue_from = -1;
  impl_->vad_hard_cut = -1;
  impl_->committed = 0;
  impl_->last_commit_try = 0;
  impl_->speech_started = false;
  impl_->partial_t0 = 0.0;
  impl_->last_partial_sample = 0;
  impl_->last_partial_start = -1;
  impl_->last_partial_len = 0.0;
  impl_->partial_cost = 0.0;
  impl_->partial_origin = -1;
  impl_->last_turn_try = 0;
  impl_->turn_checked = 0;
  impl_->preroll_from = -1;
  impl_->merger.Clear();
  /* The stream clock restarts at sample 0: window embeddings cached under the
   * old positions would hit for different audio. */
  if (diarizer_) diarizer_->ClearEmbedCache();
#if SHERPA_EMBED_ASR_HAS_SHERPA
  if (impl_->vad) SherpaOnnxVoiceActivityDetectorReset(impl_->vad);
#endif
  return true;
}

}  // namespace sherpa_embed_asr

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
#include "finalize_split.hpp"
#include "stream_cuts.hpp"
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
#include "engine_impl.hpp"

namespace sherpa_embed_asr {

Engine::Engine() = default;

Engine::~Engine() {
  queue_.Stop();
  if (correction_) {
    correction_->Shutdown();
    correction_.reset();
  }
  if (polish_) {
    polish_->Shutdown();
    polish_.reset();
  }
#if SHERPA_EMBED_ASR_HAS_SHERPA
  if (impl_) {
    for (auto& c : impl_->channels) {
      if (c->vad) SherpaOnnxDestroyVoiceActivityDetector(c->vad);
      c->vad = nullptr;
    }
    if (impl_->asr_builder.joinable()) impl_->asr_builder.join();
    impl_->asr.reset();
    if (impl_->recognizer) SherpaOnnxDestroyOfflineRecognizer(impl_->recognizer);
    if (impl_->verify_recognizer) SherpaOnnxDestroyOfflineRecognizer(impl_->verify_recognizer);
  }
#endif
}

bool Engine::InCallback() const { return sink_.InCallback(); }

bool Engine::InitCorrection(const std::string& model, std::string* why) {
#if !SHERPA_EMBED_ASR_HAS_SHERPA
  (void)model;
  *why = "built without sherpa-onnx";
  return false;
#else
  /* the re-decode recognizer (Engine::VerifyRecognizer): created on the first
   * re-decode, so the engine is ready without waiting for a second model load */
  const bool correction = impl_->opt.correction_suggest;
  impl_->verify_wanted = correction;
  impl_->token_chars = LoadTokenChars(impl_->tokens);
  CorrectionParams p;
  p.auto_prob = impl_->opt.correction_auto_prob;
  p.suggest_prob = impl_->opt.correction_suggest_prob;
  p.low_logprob = impl_->opt.llm_low_logprob;
  p.lm_surprisal = impl_->opt.correction_lm_surprisal;
  p.lm_min_logprob = impl_->opt.correction_lm_min_logprob;
  p.candidates = std::max<int32_t>(1, impl_->opt.correction_candidates);
  p.hotword_score = impl_->opt.correction_hotword_score;
  p.comma_delta = impl_->opt.correction_comma_delta;
  p.repack = impl_->opt.correction_repack;
  p.session_terms = std::max<int32_t>(0, impl_->opt.correction_session_terms);
  p.light = impl_->opt.correction_lm != "lfm";
  p.light_lm = impl_->opt.seibunka_lm.empty() ? ResolveUnder(impl_->root, "configs/seibunka_ngram.bin")
                                              : ResolveUnder(impl_->root, impl_->opt.seibunka_lm);
  p.light_surprisal = impl_->opt.correction_ngram_surprisal;
  p.term_min_count = std::max<int32_t>(1, impl_->opt.correction_term_min_count);
  p.redecode_logprob = impl_->opt.correction_redecode_logprob;
  p.correction = correction;
  p.seibunka = impl_->opt.seibunka;
  p.sb.window = std::max<int32_t>(0, impl_->opt.seibunka_window);
  p.sb.margin = impl_->opt.seibunka_margin;
  p.sb.fillers = impl_->opt.seibunka_fillers;
  p.seibunka_dict = ResolveUnder(impl_->root, impl_->opt.seibunka_dict);
  p.seibunka_lm = impl_->opt.seibunka_lm.empty() ? std::string() : ResolveUnder(impl_->root, impl_->opt.seibunka_lm);
  p.queue_max = impl_->opt.text_queue_max;
  p.seibunka_ranker = impl_->opt.seibunka_ranker.empty() ? std::string() : ResolveUnder(impl_->root, impl_->opt.seibunka_ranker);
  p.seibunka_ranker_weight = impl_->opt.seibunka_ranker_weight;
  p.seibunka_single_margin = impl_->opt.seibunka_single_margin;
  p.seibunka_keep = impl_->opt.seibunka_keep.empty() ? std::string() : ResolveUnder(impl_->root, impl_->opt.seibunka_keep);
  CorrectionHooks h;
  if (correction) h.redecode = [this](const std::vector<float>& a, const std::string& hw) { return Redecode(a, hw); };
  h.postprocess = [this](const std::string& raw, const std::vector<float>& t, bool cut) {
    return PostprocessText(raw, t, cut);
  };
  h.emit = [this](const CorrectionResult& r) { EmitCorrection(r); };
  /* user terms are candidates too (out-of-domain words) */
  h.dictionary_hotwords = impl_->dictionary.Hotwords(impl_->token_chars, impl_->opt.correction_hotword_score);
  h.live_hotwords = [this]() {
    std::lock_guard<std::mutex> lock(impl_->asr_mu);
    return impl_->live_hotwords_corr;
  };
  correction_ = std::make_unique<CorrectionRuntime>();
  std::string err;
  if (!correction_->Init(model, p, std::move(h), &err)) {
    *why = err;
    impl_->verify_wanted = false;
    return false;
  }
  if (impl_->opt.seibunka && !correction_->SeibunkaOn()) *why = "seibunka: " + correction_->SeibunkaWarning();
  if (correction && !correction_->CorrectionOn()) {
    /* 正文化 runs on the n-gram, but the correction needs LFM2.5 */
    *why = (why->empty() ? "" : *why + "; ") + "correction: " + correction_->CorrectionWarning();
    impl_->verify_wanted = false;
  }
  return true;
#endif
}

bool Engine::WantTokens() const { return impl_->opt.llm_context || impl_->opt.correction_suggest; }

void Engine::EmitCorrection(const CorrectionResult& r) {
  if (r.normalized) transcript_.SetNormalized(r.session_t0, r.session_t1, r.text);
  else if (r.applied) transcript_.ReplaceText(r.session_t0, r.session_t1, r.original, r.text);
  sink_.Batch([&](const EventSink::Deliver& deliver) {
    AsrEvent ev{};
    ev.type = r.normalized ? ASR_EVENT_NORMALIZED : ASR_EVENT_CORRECTION;
    ev.text = r.text.c_str();
    ev.raw_text = r.original.c_str();
    ev.turn_index = static_cast<int32_t>(r.id);
    ev.t0_unix = r.t0_unix;
    ev.t1_unix = r.t1_unix;
    ev.correction_applied = r.applied ? 1 : 0;
    ev.correction_prob = r.prob;
    ev.correction_options = r.options_json.empty() ? nullptr : r.options_json.c_str();
    deliver(ev);
  });
}

int32_t Engine::PoolAsrThreads(int32_t asr_threads) const {
  /* asr_pool_threads > 0: as given. 0 = auto: the cores shared by the pool
   * (N concurrent decodes x T spinning ORT threads must not exceed them;
   * docs/CPU_OVERSUBSCRIPTION.md), at least 1, at most num_threads_asr. */
  if (impl_->opt.asr_pool_threads > 0) return impl_->opt.asr_pool_threads;
  const int32_t cores = static_cast<int32_t>(std::thread::hardware_concurrency());
  const int32_t c = cores > 0 ? cores : 2;
  /* B1: partials share the recognizer and decode alone (the pool is idle
   * then), so with partials on keep 2 threads for them (4 cores: partial
   * 77 ms like before the pool, e2e RTF 0.031 vs 0.034); without partials
   * 1 thread per decode gives the most throughput (0.025). */
  const int32_t share = impl_->opt.emit_partials ? c / 2 : c / std::max(1, pool_size_);
  return std::max(1, std::min(asr_threads, share));
}

void Engine::Emit(const AsrEvent& event) { sink_.Emit(event); }

void Engine::OpenStream(int32_t first_samples) {
  using clock = std::chrono::system_clock;
  const double now = std::chrono::duration<double>(clock::now().time_since_epoch()).count() -
                     static_cast<double>(first_samples) / kSampleRate; /* first sample's capture time */
  if (session_epoch_unix_ <= 0.0) {
    session_epoch_unix_ = now;
    time_offset_ = 0.0;
  } else {
    time_offset_ = std::max(now - session_epoch_unix_, session_end_);
  }
  stream_open_ = true;
}

void Engine::StampUnix(AsrEvent* ev, double offset) const {
  if (session_epoch_unix_ <= 0.0) return;
  ev->t0_unix = session_epoch_unix_ + offset + ev->t0_sec;
  ev->t1_unix = session_epoch_unix_ + offset + ev->t1_sec;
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
  sink_.Set(callback, user_data); /* waits while the worker is emitting */
}

bool Engine::Init(const AsrConfig& config_in, const char* options_in) {
  const auto init_t0 = std::chrono::steady_clock::now();
  auto since = [](std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
  };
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
  if (impl_->opt.audio_conditioning) {
    AudioConditioningParams ap;
    ap.hpf_hz = std::max(0.0, impl_->opt.audio_hpf_hz);
    ap.gain = impl_->opt.audio_gain;
    ap.max_gain_db = std::max(0.0, impl_->opt.audio_max_gain_db);
    ap.notch = impl_->opt.audio_notch;
    ap.vad_hpf_hz = std::max(0.0, impl_->opt.audio_vad_hpf_hz);
    ap.asr_filter = impl_->opt.audio_asr_filter;
    impl_->Ch(0).conditioner.Init(ap);
    impl_->cond_params = ap;
    impl_->cond_on = true;
    impl_->Ch(0).vad_split = impl_->opt.audio_gain_scope == "vad" || ap.vad_hpf_hz > 0 || !ap.asr_filter;
  }
  queue_.Configure(
      async_ ? pool_size_ : 0, 32,
      [this](PreDecode& p) {
        p.whole.text = RunAsr(p.audio->data(), static_cast<int32_t>(p.audio->size()), &p.whole.wall, &p.whole.times,
                              WantTokens() ? &p.whole.tokens : nullptr);
      },
      [this](FinalJob& job) {
        auto lock = WorkLock();
        job_offset_ = job.time_offset;
        job_channel_ = job.channel;
        FinalizeAudio(*job.audio, job.audio_t0, job.speech_t0, job.speech_t1, job.cut_end, job.pre.get());
      });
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
  impl_->ring_capacity = static_cast<int64_t>((longest + 2.0 * impl_->opt.speech_pad_sec + 2.0) * kSampleRate);
  impl_->Ch(0).ring.SetCapacity(impl_->ring_capacity);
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
    /* BiGRU of the ensemble: quietly off when its file is missing */
    if (!impl_->opt.punct_nn_model.empty()) impl_->punct.LoadNn(R(impl_->opt.punct_nn_model), &perr);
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
    vp.closed_set = impl_->opt.voiceprint_closed_set;
    vp.closed_floor = impl_->opt.voiceprint_closed_floor;
    vp.closed_margin = impl_->opt.voiceprint_closed_margin;
    vp.closed_center = impl_->opt.voiceprint_closed_center;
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
    /* loaded below, in parallel with the recognizer */
  } else {
    diarizer_.reset();
  }

#if !SHERPA_EMBED_ASR_HAS_SHERPA
  SetLastError("Built without sherpa-onnx (SHERPA_EMBED_ASR_HAS_SHERPA=0). "
                "Install sherpa-onnx C API and rebuild, or use the Python harness.");
  return false;
#else
  /* Startup: the speaker models and the text worker's tables load on their own
   * threads while the recognizer is created (each is mostly single-threaded
   * session / table setup). Joined before any return. */
  std::string dia_warn, text_why;
  bool text_ok = false;
  const bool want_text = impl_->opt.correction_suggest || impl_->opt.seibunka;
  std::thread dia_thread, text_thread;
  if (diarizer_) {
    dia_thread = std::thread([this, &dia_warn, since] {
      const auto t0 = std::chrono::steady_clock::now();
      try {
        diarizer_->LoadModels(&dia_warn);
      } catch (const std::exception& e) {
        dia_warn += std::string("diarization_models_failed: ") + e.what() + "; ";
      }
      init_dia_sec_ = since(t0);
    });
  }
  if (want_text) {
    const std::string model = R(CorrectionModelPath(impl_->opt.correction_model));
    text_thread = std::thread([this, model, &text_ok, &text_why, since] {
      const auto t0 = std::chrono::steady_clock::now();
      try {
        text_ok = InitCorrection(model, &text_why);
      } catch (const std::exception& e) {
        text_ok = false;
        text_why = e.what();
      }
      init_text_sec_ = since(t0);
    });
  }
  struct Joiner {
    std::thread* a;
    std::thread* b;
    ~Joiner() {
      if (a->joinable()) a->join();
      if (b->joinable()) b->join();
    }
  } joiner{&dia_thread, &text_thread};
  auto try_create = [&](const std::string& provider) -> bool {
    SherpaOnnxVadModelConfig vad_config;
    memset(&vad_config, 0, sizeof(vad_config));
    vad_config.silero_vad.model = impl_->vad_path.c_str();
    vad_config.silero_vad.threshold =
        (config.enable_diarization && impl_->opt.vad_threshold_diarization > 0.0f) ? impl_->opt.vad_threshold_diarization
                                                                                  : impl_->opt.vad_threshold;
    vad_config.silero_vad.min_silence_duration = impl_->opt.vad_min_silence;
    vad_config.silero_vad.min_speech_duration = impl_->opt.vad_min_speech;
    vad_config.silero_vad.max_speech_duration = max_speech;
    vad_config.silero_vad.window_size = kVadWindow;
    vad_config.sample_rate = kSampleRate;
    vad_config.num_threads = 1;
    vad_config.debug = config.debug ? 1 : 0;
    vad_config.provider = "cpu";
    ChannelState& ch0 = impl_->Ch(0);
    if (ch0.vad) SherpaOnnxDestroyVoiceActivityDetector(ch0.vad);
    ch0.vad = SherpaOnnxCreateVoiceActivityDetector(
        &vad_config, std::max(30.f, max_speech + 10.f));
    impl_->vad_config = vad_config;
    impl_->vad_buffer_sec = std::max(30.f, max_speech + 10.f);
    if (!ch0.vad) {
      SetLastError("Failed to create Silero VAD");
      return false;
    }
    /* python: num_threads=1 when workers > 1 — N concurrent decodes with
     * spinning ORT threads would oversubscribe the cores
     * (docs/CPU_OVERSUBSCRIPTION.md) */
    const int32_t asr_threads = config.num_threads_asr > 0 ? config.num_threads_asr : 2;
    impl_->asr_threads = pool_size_ > 1 ? PoolAsrThreads(asr_threads) : asr_threads;
    impl_->asr_debug = config.debug != 0;
    if (impl_->recognizer) SherpaOnnxDestroyOfflineRecognizer(impl_->recognizer);
    /* greedy search unless the dictionary gave hotwords; hotwords added later
     * (asr_engine_set_hotwords) switch to beam search in the background */
    impl_->recognizer = impl_->CreateAsr(provider, !impl_->hotwords.empty());
    if (!impl_->recognizer) {
      SetLastError("Failed to create OfflineRecognizer with provider=" + provider);
      return false;
    }
    return true;
  };
  const std::string base = ProviderBase(impl_->provider);
  const auto asr_t0 = std::chrono::steady_clock::now();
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
    std::lock_guard<std::mutex> lock(impl_->asr_mu);
    impl_->asr_provider = impl_->provider_used;
    impl_->asr_beam = !impl_->hotwords.empty();
    impl_->dict_hotwords = impl_->hotwords;
    impl_->asr = std::shared_ptr<const SherpaOnnxOfflineRecognizer>(
        impl_->recognizer, [](const SherpaOnnxOfflineRecognizer* r) { SherpaOnnxDestroyOfflineRecognizer(r); });
    impl_->recognizer = nullptr;
  }
  init_asr_sec_ = since(asr_t0);
  if (dia_thread.joinable()) dia_thread.join();
  if (text_thread.joinable()) text_thread.join();
  warn += dia_warn;
  if (want_text) {
    /* before the warnings are published: correction_unavailable is one.
     * 正文化 is on by default: when its model / table / llama.cpp is missing
     * it stays off quietly, unless the host asked for it (seibunka=1). */
    const std::string opts_s(options);
    const bool asked_seibunka = opts_s.find("seibunka=1") != std::string::npos ||
                                opts_s.find("seibunka=true") != std::string::npos;
    /* the correction too is on by default (docs/LIGHT_CORRECTION.md): warn
     * only when the host asked for it */
    const bool asked_correction = opts_s.find("correction_suggest=1") != std::string::npos ||
                                  opts_s.find("correction_suggest=true") != std::string::npos ||
                                  opts_s.find("correction_lm=lfm") != std::string::npos;
    const std::string& why = text_why;
    if (!text_ok) {
      if (asked_correction) warn += "correction_unavailable: " + why + "; ";
      else if (asked_seibunka) warn += "seibunka_unavailable: " + why + "; ";
      correction_.reset();
    } else if (asked_correction && !correction_->CorrectionOn()) {
      warn += "correction_unavailable: " + why + "; ";
    } else if (!why.empty() && asked_seibunka) {
      warn += "seibunka_unavailable: " + why + "; ";
    }
  }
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
  init_total_sec_ = since(init_t0);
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
  sink_.Batch([&](const EventSink::Deliver& deliver) {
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
      deliver(er);
    }
    last_polish_text_ = text;
    AsrEvent ev{};
    ev.type = ASR_EVENT_POLISHED;
    ev.text = last_polish_text_.c_str();
    ev.raw_text = original.c_str();
    ev.t0_sec = t0_sec;
    ev.t1_sec = t1_sec;
    ev.turn_index = -1;
    deliver(ev);
  });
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
  if (correction_) {
    out.correction_pending = correction_->Pending();
    out.correction_applied = correction_->Applied();
    out.correction_suggested = correction_->Suggested();
    out.correction_wall_sec = correction_->WallSec();
    out.seibunka_normalized = correction_->Normalized();
    out.correction_cpu_sec = correction_->CpuSec();
    out.seibunka_active = correction_->SeibunkaOn() ? 1 : 0;
    out.seibunka_lfm = std::string(correction_->SeibunkaScorer()) == "lfm" ? 1 : 0;
    out.seibunka_ranker = std::string(correction_->SeibunkaScorer()) == "ngram+ranker" ? 1 : 0;
    out.correction_active = correction_->CorrectionOn() ? 1 : 0;
    out.correction_lfm = std::string(correction_->CorrectionScorer()) == "lfm" ? 1 : 0;
    out.session_terms = static_cast<int32_t>(correction_->SessionTerms().size());
    out.text_degraded = correction_->Degraded();
    out.text_latency_max_sec = correction_->LatencyMaxSec();
    out.text_latency_mean_sec = correction_->LatencyMeanSec();
  }
  out.diarization_active = diarizer_ ? 1 : 0;
  if (impl_ && impl_->Ch(0).conditioner.Enabled()) {
    AudioConditioningStats a;
    {
      std::lock_guard<std::mutex> lock(impl_->audio_stats_mu);
      a = impl_->Ch(0).audio_stats;
    }
    out.audio_conditioning = 1;
    out.audio_gain_db = a.gain_db;
    out.audio_speech_dbfs = a.speech_dbfs;
    out.audio_noise_dbfs = a.noise_dbfs;
    out.audio_hum_hz = a.hum_hz;
    out.audio_clipped = a.clipped;
  }
  if (impl_) {
    std::lock_guard<std::mutex> lock(impl_->audio_stats_mu);
    out.input_channels = impl_->input_channels;
    out.input_mode_used = impl_->input_mode_used;
    out.input_level_diff_db = impl_->input_level_diff_db;
    out.input_coherence = impl_->input_coherence;
    out.input_lag_ms = impl_->input_lag_ms;
  }
  out.init_total_sec = init_total_sec_;
  out.init_asr_sec = init_asr_sec_;
  out.init_diarization_sec = init_dia_sec_;
  out.init_text_sec = init_text_sec_;
  out.punct_model = impl_->opt.punctuation == 2 ? (impl_->punct.Loaded() ? impl_->punct.Kind() : "rule")
                    : impl_->opt.punctuation == 1 ? "rule" : "off";
  return out;
}

void Engine::PublishStats() {
  std::lock_guard<std::mutex> g(stats_mu_);
  published_ = stats_;
  speakers_pub_ = diarizer_ ? diarizer_->SpeakerCount() : 0;
}

bool Engine::ResetDiarization() {
  if (!impl_) return false;
  const bool ok = Drain();
  auto lock = WorkLock();
  transcript_.Clear();
  if (correction_) correction_->ClearSession();
  if (diarizer_) diarizer_->Reset();
  impl_->channel_speakers.clear();
  impl_->merger.Clear();
  PublishStats();
  return ok;
}

void Engine::ClearTranscript() {
  auto lock = WorkLock();
  transcript_.Clear();
  if (correction_) correction_->ClearSession(); /* new meeting: new terms */
}

int32_t Engine::Relabel(int32_t num_speakers) {
  if (!diarizer_) return 0;
  Drain(); /* python relabel_speakers: after the queued finals */
  auto lock = WorkLock();
  const std::vector<RelabelSegment> segs = diarizer_->Relabel(num_speakers);
  EmitRelabel(segs, true);
  return static_cast<int32_t>(segs.size());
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
  const double off = time_offset_; /* host times are of the current stream */
  const auto segs = diarizer_->LabelSpeaker(
      t0 + off, t1 + off, speaker_id ? speaker_id : "",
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
      diarizer_->RejectSpeaker(t0 + time_offset_, t1 + time_offset_, speaker_id ? speaker_id : "", &err);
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
  const auto segs = diarizer_->UnlabelSpeaker(t0 + time_offset_, t1 + time_offset_, &err);
  if (!err.empty() && segs.empty()) {
    SetLastError(err);
    return -1;
  }
  EmitRelabel(segs, false);
  return static_cast<int32_t>(segs.size());
}

int32_t Engine::MergeSpeakers(const char* from, const char* into) {
  if (impl_->separate || !impl_->channel_speakers.empty()) {
    SetLastError("the speakers are the input channels (input_mode=separate): rename them instead");
    return -1;
  }
  if (!diarizer_) {
    SetLastError("diarization off");
    return -1;
  }
  Drain();
  auto lock = WorkLock();
  std::string err;
  const auto segs = diarizer_->MergeSpeakers(from ? from : "", into ? into : "", &err);
  if (segs.empty()) {
    SetLastError(err.empty() ? "nothing to merge" : err);
    return -1;
  }
  EmitRelabel(segs, "user");
  return static_cast<int32_t>(segs.size());
}

int32_t Engine::MoveSegment(double t0, double t1, const char* speaker_id, std::string* new_id) {
  if (impl_->separate || !impl_->channel_speakers.empty()) {
    SetLastError("the speakers are the input channels (input_mode=separate): rename them instead");
    return -1;
  }
  if (!diarizer_) {
    SetLastError("diarization off");
    return -1;
  }
  Drain();
  auto lock = WorkLock();
  std::string err;
  const auto segs =
      diarizer_->MoveSegment(t0 + time_offset_, t1 + time_offset_, speaker_id ? speaker_id : "", &err, new_id);
  if (segs.empty()) {
    SetLastError(err.empty() ? "no piece at that time" : err);
    return -1;
  }
  EmitRelabel(segs, "user");
  return static_cast<int32_t>(segs.size());
}

int32_t Engine::RenameSpeaker(const char* speaker_id, const char* display_name) {
  if (speaker_id && *speaker_id) {
    Drain();
    auto lock = WorkLock();
    auto it = impl_->channel_speakers.find(speaker_id);
    if (it == impl_->channel_speakers.end()) {
      /* a channel that has not spoken yet: its id is known from channel_speakers / ch_N */
      for (const auto& c : impl_->channels)
        if (c->index >= 0 && c->speaker == speaker_id) it = impl_->channel_speakers.emplace(speaker_id, Impl::ChannelSpeaker{}).first;
    }
    if (it != impl_->channel_speakers.end()) {
      it->second.name = display_name ? display_name : "";
      std::vector<RelabelSegment> segs;
      for (const auto& sp : it->second.spans) segs.push_back({sp.first, sp.second, speaker_id, speaker_id});
      if (segs.empty()) return 0;
      EmitRelabel(segs, "user");
      return static_cast<int32_t>(segs.size());
    }
  }
  if (!diarizer_) {
    SetLastError("diarization off");
    return -1;
  }
  Drain();
  auto lock = WorkLock();
  if (!speaker_id || !*speaker_id) {
    SetLastError("speaker_id required");
    return -1;
  }
  diarizer_->RenameSpeaker(speaker_id, display_name ? display_name : "");
  /* hosts redraw from the relabel events, which now carry the name */
  const auto segs = diarizer_->HistoryRows(); /* unchanged ids, now with the name */
  EmitRelabel(segs, "user");
  return static_cast<int32_t>(segs.size());
}

int32_t Engine::SetHotwords(const char* terms) {
#if !SHERPA_EMBED_ASR_HAS_SHERPA
  (void)terms;
  SetLastError("built without sherpa-onnx");
  return -1;
#else
  if (!impl_->asr) {
    SetLastError("engine not ready");
    return -1;
  }
  if (impl_->token_chars.empty()) impl_->token_chars = LoadTokenChars(impl_->tokens);
  std::vector<std::string> ok, bad;
  std::string lines, lines_corr;
  const std::string all = terms ? terms : "";
  size_t pos = 0;
  while (pos <= all.size()) {
    size_t end = all.find('\n', pos);
    if (end == std::string::npos) end = all.size();
    std::string term = all.substr(pos, end - pos);
    pos = end + 1;
    /* "term", "term:score" or "term<TAB>score" */
    double score = 0.0;
    const size_t sep = term.find_last_of(":\t");
    if (sep != std::string::npos && sep + 1 < term.size()) {
      char* stop = nullptr;
      const double v = std::strtod(term.c_str() + sep + 1, &stop);
      if (stop && *stop == '\0' && v > 0.0) {
        score = v;
        term.resize(sep);
      }
    }
    while (!term.empty() && std::isspace(static_cast<unsigned char>(term.back()))) term.pop_back();
    size_t b = 0;
    while (b < term.size() && std::isspace(static_cast<unsigned char>(term[b]))) ++b;
    term = term.substr(b);
    if (term.empty() || std::find(ok.begin(), ok.end(), term) != ok.end()) continue;
    const std::u32string u = Utf8ToU32(term);
    const std::string line = TermDictionaryNative::HotwordLine(u, score, impl_->opt.hotwords_score, impl_->token_chars);
    if (line.empty()) {
      bad.push_back(term); /* a character the model cannot output */
      continue;
    }
    ok.push_back(term);
    lines += (lines.empty() ? "" : "\n") + line;
    lines_corr += (lines_corr.empty() ? "" : "\n") +
                  TermDictionaryNative::HotwordLine(u, score, impl_->opt.correction_hotword_score, impl_->token_chars);
  }
  bool build = false;
  {
    std::lock_guard<std::mutex> lock(impl_->asr_mu);
    impl_->live_terms = ok;
    impl_->live_rejected = bad;
    impl_->live_hotwords = lines;
    impl_->live_hotwords_corr = lines_corr;
    if (!lines.empty() && !impl_->asr_beam && !impl_->asr_building) {
      impl_->asr_building = true;
      build = true;
    }
  }
  if (build) {
    /* greedy search ignores hotwords and sherpa-onnx cannot switch a made
     * recognizer: make a beam-search one in the background (1 s here, several
     * on a slow PC) and swap it in; finals keep decoding meanwhile */
    if (impl_->asr_builder.joinable()) impl_->asr_builder.join();
    impl_->asr_builder = std::thread([this] {
      const SherpaOnnxOfflineRecognizer* r = impl_->CreateAsr(impl_->asr_provider, true);
      std::lock_guard<std::mutex> lock(impl_->asr_mu);
      if (r) {
        impl_->asr = std::shared_ptr<const SherpaOnnxOfflineRecognizer>(
            r, [](const SherpaOnnxOfflineRecognizer* p) { SherpaOnnxDestroyOfflineRecognizer(p); });
        impl_->asr_beam = true;
      }
      impl_->asr_building = false;
    });
  }
  return static_cast<int32_t>(ok.size());
#endif
}

int32_t Engine::EditFinal(double t0, double t1, const char* text, bool learn, std::vector<std::string>* added) {
  std::string before;
  const std::string after = text ? text : "";
  if (after.empty()) {
    SetLastError("empty text");
    return -1;
  }
  if (!transcript_.EditText(t0 + time_offset_, t1 + time_offset_, after, &before)) {
    SetLastError("no final at that time (the session transcript was cleared?)");
    return -1;
  }
  if (!learn) return 0;
  std::vector<std::string> terms = TermsFromEdit(before, after);
  if (terms.empty()) return 0;
  std::vector<std::string> all;
  {
#if SHERPA_EMBED_ASR_HAS_SHERPA
    std::lock_guard<std::mutex> lock(impl_->asr_mu);
    all = impl_->live_terms;
#endif
  }
  std::vector<std::string> fresh;
  for (const auto& t : terms)
    if (std::find(all.begin(), all.end(), t) == all.end()) {
      all.push_back(t);
      fresh.push_back(t);
    }
  if (fresh.empty()) return 0;
  std::string joined;
  for (const auto& t : all) joined += (joined.empty() ? "" : "\n") + t;
  if (SetHotwords(joined.c_str()) < 0) return -1;
  int32_t n = 0;
  {
#if SHERPA_EMBED_ASR_HAS_SHERPA
    std::lock_guard<std::mutex> lock(impl_->asr_mu);
    for (const auto& t : fresh)
      if (std::find(impl_->live_terms.begin(), impl_->live_terms.end(), t) != impl_->live_terms.end()) {
        if (added) added->push_back(t);
        ++n;
      }
#endif
  }
  return n;
}

std::string Engine::HotwordsJson() const {
#if !SHERPA_EMBED_ASR_HAS_SHERPA
  return "{}";
#else
  std::lock_guard<std::mutex> lock(impl_->asr_mu);
  auto list = [](const std::vector<std::string>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) {
      s += i ? ",\"" : "\"";
      for (char c : v[i]) {
        if (c == '"' || c == '\\') s += '\\';
        if (static_cast<unsigned char>(c) >= 0x20) s += c;
      }
      s += "\"";
    }
    return s + "]";
  };
  /* active: finals decode with them now; pending: the beam-search recognizer is being made */
  const bool active = impl_->asr_beam && !impl_->live_terms.empty();
  return "{\"terms\":" + list(impl_->live_terms) + ",\"rejected\":" + list(impl_->live_rejected) +
         ",\"active\":" + (active ? "true" : "false") + ",\"pending\":" + (impl_->asr_building ? "true" : "false") +
         ",\"dictionary\":" + (impl_->dict_hotwords.empty() ? "false" : "true") + "}";
#endif
}

std::string Engine::SpeakersJson() const {
  auto lock = WorkLock();
  if (!impl_->channel_speakers.empty()) {
    /* input_mode=separate: the channels' speakers (same fields as diarization) */
    std::vector<std::pair<std::string, const Impl::ChannelSpeaker*>> rows;
    for (const auto& kv : impl_->channel_speakers)
      if (kv.second.pieces > 0) rows.emplace_back(kv.first, &kv.second);
    std::stable_sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second->sec > b.second->sec; });
    auto esc = [](const std::string& s) {
      std::string o;
      for (char c : s) {
        if (c == '"' || c == '\\') o += '\\';
        if (static_cast<unsigned char>(c) < 0x20) continue;
        o += c;
      }
      return o;
    };
    std::string js = "[";
    char buf[160];
    for (size_t i = 0; i < rows.size(); ++i) {
      const auto& r = *rows[i].second;
      std::snprintf(buf, sizeof(buf), ",\"seconds\":%.2f,\"pieces\":%d,\"first\":%.2f,\"last\":%.2f}", r.sec,
                    r.pieces, r.first, r.last);
      js += (i ? "," : "") + std::string("{\"id\":\"") + esc(rows[i].first) + "\",\"name\":\"" + esc(r.name) + "\"" + buf;
    }
    return js + "]";
  }
  return diarizer_ ? diarizer_->SpeakersJson() : "[]";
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

bool Engine::SetRuntimeOptions(const char* options) {
  if (!impl_) return false;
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
    if (!IsRuntimeOption(key) || item.find('=') == std::string::npos) {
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

}  // namespace sherpa_embed_asr

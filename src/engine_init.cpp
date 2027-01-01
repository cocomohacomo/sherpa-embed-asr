/**
 * @file engine_init.cpp
 * @brief Engine::Init: options → files → text parts and diarizer → models (in parallel) → ready.
 */
#include <algorithm>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <thread>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

#include "engine_impl.hpp"
#include "file_io.hpp"
#include "path_util.hpp"
#include "sherpa_embed_asr/install_root.hpp"
#include "sherpa_embed_asr/voiceprint.hpp"
#include "sherpa_runtime.hpp"
#include "text_params.hpp"

namespace sherpa_embed_asr {

namespace {

bool OptionKeySet(const std::string& opts, const std::string& key) {
  const std::string needle = key + "=";
  size_t pos = 0;
  while (pos <= opts.size()) {
    size_t end = opts.find_first_of(";\n", pos);
    if (end == std::string::npos) end = opts.size();
    const std::string item = TrimAscii(opts.substr(pos, end - pos));
    if (item.size() >= needle.size() && item.compare(0, needle.size(), needle) == 0) return true;
    if (end == opts.size()) break;
    pos = end + 1;
  }
  return false;
}

/* In-process LLM scoring is retired: LLM-Context is the only LLM interface
 * (docs/LLM_INTERFACE.md). Hosts that still ask for it (correction_lm=llm|lfm,
 * a GGUF in correction_model) get the n-gram and a warning. */
[[maybe_unused]] bool CorrectionAskedForRetiredLlm(const std::string& lm, const std::string& user_opts) {
  if (lm == "llm" || lm == "lfm") return true;
  return OptionKeySet(user_opts, "correction_model") || OptionKeySet(user_opts, "correction_model_path");
}

/* The models are read, converted and packed: what that took is free again, in holes the C library
 * keeps (35-50 MB with glibc; Windows gives large blocks back by itself). */
[[maybe_unused]] void ReturnFreedMemory() {
#if defined(__GLIBC__)
  malloc_trim(0);
#endif
}

double SecondsSince(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

/* One part of the start beside the recognizer. Native builds run it on a thread. Browser WASM
 * builds without pthread support must not construct std::thread: Emscripten may throw
 * std::system_error(resource unavailable), aborting ASR initialization; there it runs at once. */
class StartupTask {
 public:
  StartupTask() = default;
  ~StartupTask() { Wait(); } /* a joinable std::thread destroyed would terminate */
  StartupTask(const StartupTask&) = delete;
  StartupTask& operator=(const StartupTask&) = delete;
  /* *sec = how long it took; an exception's text goes to `failed` */
  void Start(double* sec, std::function<void()> work, std::function<void(const char*)> failed) {
    auto run = [sec, work = std::move(work), failed = std::move(failed)] {
      const auto t0 = std::chrono::steady_clock::now();
      try {
        work();
      } catch (const std::exception& e) {
        failed(e.what());
      }
      *sec = SecondsSince(t0);
    };
#if defined(__EMSCRIPTEN__)
    run();
#else
    thread_ = std::thread(std::move(run));
#endif
  }
  void Wait() {
#if !defined(__EMSCRIPTEN__)
    if (thread_.joinable()) thread_.join();
#endif
  }

 private:
#if !defined(__EMSCRIPTEN__)
  std::thread thread_;
#endif
};

}  // namespace

/* what the steps of one Init hand on */
struct Engine::Startup {
  std::string options, unknown; /* the options as parsed; the names nobody knows */
  std::string warn;
  TransducerFiles wanted; /* the ASR files by name; impl_->asr_files = the ones found */
  float max_speech_sec = 0.f;
};

bool Engine::Init(const AsrConfig& config_in, const char* options_in) {
  const auto t0 = std::chrono::steady_clock::now();
  ready_ = false;
  init_warnings_.clear();
  if (std::string why; !PrepareSherpaRuntime(&why)) {
    SetLastError(why, ASR_ERR_INTERNAL);
    return false;
  }
  Startup s;
  if (!InitOptions(config_in, options_in, &s)) return false;
  InitWorkers();
  if (!InitFiles(&s)) return false;
  InitText(&s);
  InitDiarizer(&s);
  if (!InitModels(&s)) return false;
  /* In-process polish is retired. ASR_EVENT_POLISHED stays reserved;
   * asr_polish_* are no-ops (c_api.cpp). */
  if (impl_->config.polish_level != ASR_POLISH_OFF) s.warn += "polish_retired: use llm_context (docs/LLM_INTERFACE.md); ";
  std::string msg;
  if (!s.unknown.empty()) msg = "unknown options ignored: " + s.unknown;
  if (!s.warn.empty()) msg += (msg.empty() ? "" : " | ") + s.warn;
  SetLastError(std::move(msg), ASR_OK); /* created: what is left are warnings */
  init_warnings_ = s.warn;
  init_total_sec_ = SecondsSince(t0);
  PublishStats(); /* a reader during the first utterance */
  ready_ = true;
  AsrEvent ready{};
  ready.type = ASR_EVENT_METRICS;
  ready.provider_used = impl_->provider_used.c_str();
  ready.fell_back_to_cpu = stats_.fell_back_to_cpu ? 1 : 0;
  ready.text = "engine_ready";
  ready.turn_index = -1;
  ready.speaker_count = diarizer_ ? diarizer_->SpeakerCount() : 0;
  ready.raw_text = s.warn.c_str();
  Emit(ready);
  return true;
}

bool Engine::InitOptions(const AsrConfig& config_in, const char* options_in, Startup* s) {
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
  s->options = prep.options;
  ParseOptions(s->options.c_str(), &impl_->opt, &s->unknown);
  if (const std::string bad = OptionRangeError(impl_->opt, config); !bad.empty()) {
    SetLastError("invalid options: " + bad, ASR_ERR_INVALID_ARGUMENT);
    return false;
  }
  SetInputRate(impl_->opt.input_sample_rate);
  if (audit_) {
    std::fclose(audit_);
    audit_ = nullptr;
  }
  if (!impl_->opt.audit_log.empty()) {
    /* decisions with the finals' text: owner-only (file_io), any UTF-8 path */
    std::string aerr;
    audit_ = OpenPrivateFile(impl_->opt.audit_log, &aerr);
    if (!audit_) s->warn += "audit_log: " + aerr + "; ";
  }
  return true;
}

void Engine::InitWorkers() {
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
    impl_->cond_params = ap; /* every channel (Impl::InitChannel) */
    impl_->cond_on = true;
    impl_->vad_split = impl_->opt.audio_gain_scope == "vad" || ap.vad_hpf_hz > 0 || !ap.asr_filter;
  }
  queue_.Configure(
      async_ ? pool_size_ : 0, 32,
      [this](PreDecode& p) {
        p.whole.text = RunAsr(p.audio->data(), static_cast<int32_t>(p.audio->size()), &p.whole.wall, &p.whole.times,
                              WantTokens() ? &p.whole.tokens : nullptr, false, &p.whole.lang, p.cut_start,
                              p.before.get(), p.faint);
      },
      [this](FinalJob& job) {
        auto lock = WorkLock();
        job_.offset = job.time_offset;
        job_.channel = job.channel;
        job_.lost_head_sec = job.lost_head_sec;
        job_.faint = job.faint;
        FinalizeAudio(*job.audio, job.audio_t0, job.speech_t0, job.speech_t1, job.cut_end, job.pre.get(),
                      job.cut_start, job.before.get());
      });
}

bool Engine::InitFiles(Startup* s) {
  const AsrConfig& config = impl_->config;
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
  /* the ASR model: the named files, else the folder's own (another
   * sherpa-onnx transducer drops in by model_dir alone; asr_model.hpp) */
  TransducerFiles& wanted = s->wanted;
  wanted.encoder = config.encoder_path ? R(config.encoder_path) : SchemaDefault("encoder");
  wanted.decoder = config.decoder_path ? R(config.decoder_path) : SchemaDefault("decoder");
  wanted.joiner = config.joiner_path ? R(config.joiner_path) : SchemaDefault("joiner");
  wanted.tokens = config.tokens_path ? R(config.tokens_path) : SchemaDefault("tokens");
  impl_->asr_files = FindTransducer(impl_->model_dir, wanted);
  impl_->provider = (config.provider && config.provider[0] != '\0') ? config.provider : kDefaultProvider;
  impl_->rtf_warn = config.rtf_warn_threshold > 0.f ? config.rtf_warn_threshold : 1.2f;
  const float max_speech = s->max_speech_sec = config.max_speech_sec > 0.f ? config.max_speech_sec : 20.f;
  /* Longest open utterance: the VAD cut, or the forced early commit
   * (python _ring_capacity); max_speech_sec below it dropped the head. */
  double longest = max_speech;
  if (impl_->opt.early_commit_sec > 0.0 && impl_->opt.early_commit_force_factor > 0.0)
    longest = std::max(longest, impl_->opt.early_commit_force_factor * impl_->opt.early_commit_sec);
  impl_->ring_capacity = static_cast<int64_t>((longest + 2.0 * impl_->opt.speech_pad_sec + 2.0) * kSampleRate);
  impl_->merger = SpeakerTurnMergerNative(impl_->opt.turns);

  if (!FileExists(impl_->vad_path)) {
    SetLastError("VAD model not found: " + impl_->vad_path +
                  " (install root: " + (impl_->root.empty() ? std::string("cwd") : impl_->root) + ")", ASR_ERR_NOT_FOUND);
    return false;
  }
  if (const std::string missing = impl_->asr_files.Missing(); !missing.empty()) {
    SetLastError("ASR model files missing under " + impl_->model_dir + " (" + missing +
                  "; run scripts/fetch_models.sh or scripts/windows/fetch_models.ps1)", ASR_ERR_NOT_FOUND);
    return false;
  }
  /* a named file that is not there: the folder's own one is used — say so */
  for (const auto& [want, got] : {std::pair{&s->wanted.encoder, &impl_->asr_files.encoder},
                                  std::pair{&s->wanted.decoder, &impl_->asr_files.decoder},
                                  std::pair{&s->wanted.joiner, &impl_->asr_files.joiner}})
    if (FsPath(*got).filename() != FsPath(*want).filename())
      s->warn += "asr_model_file: " + FsPath(*want).filename().u8string() + " not found, using " +
              FsPath(*got).filename().u8string() + "; ";
  return true;
}

void Engine::InitText(Startup* s) {
  if (impl_->opt.punctuation == 2) {
    std::string perr;
    if (!impl_->punct.Load(impl_->opt.punct_model, &perr)) s->warn += "punct_model_missing: " + perr + "; ";
    /* BiGRU of the ensemble: quietly off when its file is missing, not when it is damaged */
    if (!impl_->opt.punct_nn_model.empty() && impl_->punct.Loaded()) {
      const std::string nn = ResolveUnder(impl_->root, impl_->opt.punct_nn_model);
      std::string nerr;
      std::error_code ec;
      if (!impl_->punct.LoadNn(nn, &nerr) && !nerr.empty() && std::filesystem::exists(FsPath(nn), ec))
        s->warn += "punct_nn_model_failed: " + nerr + "; ";
    }
    impl_->punct.cut_end_threshold = impl_->opt.punct_cut_end_threshold;
    impl_->punct.loglinear_params.cut_end_threshold = impl_->opt.punct_cut_end_threshold;
  }
  if (!impl_->opt.dictionary.empty()) {
    std::string derr;
    auto dict = std::make_shared<TermDictionaryNative>();
    if (!dict->Load(ResolveUnder(impl_->root, impl_->opt.dictionary), &derr)) {
      s->warn += "dictionary_failed: " + derr + "; ";
    } else {
      if (impl_->opt.hotwords_score > 0.f)
        impl_->hotwords = dict->Hotwords(LoadTokenChars(impl_->asr_files.tokens), impl_->opt.hotwords_score);
      impl_->dictionary = std::move(dict);
    }
  }
}

void Engine::InitDiarizer(Startup* s) {
  const AsrConfig& config = impl_->config;
  if (!config.enable_diarization) {
    diarizer_.reset();
    return;
  }
  DiarizationOptions dopt = impl_->opt.dia;
  dopt.max_speakers = config.max_speakers;
  dopt.sample_rate = kSampleRate;
  dopt.embedding_model = impl_->opt.embedding_model;
  dopt.segmentation_model = impl_->opt.segmentation_model;
  VoiceprintOptions vp;
  vp.backend = impl_->opt.diarization_backend;
  vp.bundle = impl_->opt.voiceprint_bundle;
  vp.store = UserPath(impl_->opt.voiceprint_store); /* relative: under the user folder */
  vp.calibration = impl_->opt.voiceprint_calibration;
  vp.policy = impl_->opt.voiceprint_policy.empty() ? "strict"
                                                   : impl_->opt.voiceprint_policy;
  vp.pin_identified = impl_->opt.voiceprint_pin_identified;
  vp.link_unverified = impl_->opt.voiceprint_link_unverified;
  vp.link_floor = impl_->opt.voiceprint_link_floor;
  vp.create_store = impl_->opt.voiceprint_create_store;
  vp.encrypt = impl_->opt.voiceprint_encrypt;
  vp.key_file = UserPath(impl_->opt.voiceprint_key_file);
  vp.promote_min_sec = impl_->opt.voiceprint_promote_min_sec;
  vp.promote_every_sec = impl_->opt.voiceprint_promote_every_sec;
  vp.closed_set = impl_->opt.voiceprint_closed_set;
  vp.closed_floor = impl_->opt.voiceprint_closed_floor;
  vp.closed_margin = impl_->opt.voiceprint_closed_margin;
  vp.closed_center = impl_->opt.voiceprint_closed_center;
  const bool have_files = !vp.bundle.empty() || !vp.store.empty();
  if (VoiceprintBackendOn(vp.backend) && (have_files || vp.create_store)) {
    try {
      diarizer_ = std::make_unique<IdentifyingClusterer>(dopt, vp, &s->warn);
    } catch (const std::exception& exc) {
      s->warn += std::string("voiceprint_failed: ") + exc.what() + "; ";
      diarizer_ = std::make_unique<OnlineSpeakerClusterer>(dopt);
    }
  } else {
    diarizer_ = std::make_unique<OnlineSpeakerClusterer>(dopt);
  }
  diarizer_->SetDeferSoftCap(true); /* merge after retraction (FinalizeAudio) */
  diarizer_->SetDeferred(impl_->opt.diarization_deferred, impl_->opt.diarization_deferred_margin,
                         impl_->opt.diarization_deferred_far);
  /* its models: InitModels, in parallel with the recognizer */
}

bool Engine::InitModels([[maybe_unused]] Startup* s) {
#if !SHERPA_EMBED_ASR_HAS_SHERPA
  SetLastError("Built without sherpa-onnx (SHERPA_EMBED_ASR_HAS_SHERPA=0). "
                "Install sherpa-onnx C API and rebuild, or use the Python harness.", ASR_ERR_UNSUPPORTED);
  return false;
#else
  /* OpenVINO is not a product provider. The AsrConfig fields stay so the
   * struct layout does not move; a non-cpu value fails init. */
  if (ProviderBase(impl_->provider) != "cpu") {
    SetLastError("provider must be cpu; OpenVINO is not on the product path (" + impl_->provider + ")", ASR_ERR_UNSUPPORTED);
    return false;
  }
  const bool want_text = impl_->opt.correction_suggest || impl_->opt.seibunka;
  std::string dia_warn, text_why;
  bool text_ok = false;
  StartupTask diarizer, text; /* after what they write to */
  if (diarizer_)
    diarizer.Start(&init_dia_sec_, [&] { diarizer_->LoadModels(&dia_warn); },
                   [&](const char* why) { dia_warn += std::string("diarization_models_failed: ") + why + "; "; });
  if (want_text)
    text.Start(&init_text_sec_, [&] { text_ok = InitCorrection(&text_why); }, [&](const char* why) { text_why = why; });

  const auto t0 = std::chrono::steady_clock::now();
  if (!InitVad(*s) || !InitRecognizer() || !LoadLanguages()) return false;
  init_asr_sec_ = SecondsSince(t0);
  diarizer.Wait();
  text.Wait();
  s->warn += dia_warn;
  if (want_text) CheckCorrection(text_ok, text_why, s);
  ReturnFreedMemory();
  return true;
#endif
}

#if SHERPA_EMBED_ASR_HAS_SHERPA

bool Engine::InitVad(const Startup& s) {
  const AsrConfig& config = impl_->config;
  SherpaOnnxVadModelConfig vad_config;
  memset(&vad_config, 0, sizeof(vad_config));
  /* kept in impl_: vad_config is stored there for the later channels */
  impl_->vad_model_native = NativeModelPath(impl_->vad_path);
  vad_config.silero_vad.model = impl_->vad_model_native.c_str();
  vad_config.silero_vad.threshold =
      (config.enable_diarization && impl_->opt.vad_threshold_diarization > 0.0f) ? impl_->opt.vad_threshold_diarization
                                                                                : impl_->opt.vad_threshold;
  vad_config.silero_vad.min_silence_duration = impl_->opt.vad_min_silence;
  vad_config.silero_vad.min_speech_duration = impl_->opt.vad_min_speech;
  vad_config.silero_vad.max_speech_duration = s.max_speech_sec;
  vad_config.silero_vad.window_size = kVadWindow;
  vad_config.sample_rate = kSampleRate;
  vad_config.num_threads = 1;
  vad_config.debug = config.debug ? 1 : 0;
  vad_config.provider = "cpu";
  impl_->vad_config = vad_config;
  impl_->vad_buffer_sec = std::max(30.f, s.max_speech_sec + 10.f);
  if (!impl_->InitChannel(impl_->Ch(0))) { /* channel 0: the single-channel path */
    SetLastError("Failed to create Silero VAD: " + impl_->vad_path + ModelPathHint(impl_->vad_path));
    return false;
  }
  return true;
}

bool Engine::InitRecognizer() {
  const AsrConfig& config = impl_->config;
  /* N concurrent decodes of several threads each would oversubscribe the cores
   * (docs/CPU_OVERSUBSCRIPTION.md) */
  const int32_t asr_threads = config.num_threads_asr > 0 ? config.num_threads_asr : 2;
  impl_->asr_threads = pool_size_ > 1 ? PoolAsrThreads(asr_threads) : asr_threads;
  impl_->asr_debug = config.debug != 0;
  /* modified_beam_search by default (asr_beam_search): live hotwords /
   * edit_final learning apply on the next decode with no background rebuild
   * (sherpa cannot switch a made recognizer from greedy). greedy_search
   * otherwise, unless the dictionary already gives hotwords. */
  const bool beam = impl_->opt.asr_beam_search || !impl_->hotwords.empty();
  std::shared_ptr<const AsrRecognizer> made = impl_->CreateAsr("cpu", beam);
  if (!made) {
    SetLastError("Failed to create OfflineRecognizer with provider=cpu");
    return false;
  }
  impl_->provider_used = "cpu";
  stats_.provider_used = impl_->provider_used;
  std::lock_guard<std::mutex> lock(impl_->asr_mu);
  impl_->asr_provider = impl_->provider_used;
  impl_->asr_beam = beam;
  impl_->dict_hotwords = impl_->hotwords;
  impl_->asr = std::move(made);
  return true;
}

/* what the host hears of the text worker's start */
void Engine::CheckCorrection(bool ok, const std::string& why, Startup* s) {
  /* before the warnings are published: correction_unavailable is one.
   * 正文化 is on by default: when its n-gram / table is missing
   * it stays off quietly, unless the host asked for it (seibunka=1). */
  const std::string& opts_s = s->options;
  const bool asked_seibunka = opts_s.find("seibunka=1") != std::string::npos ||
                              opts_s.find("seibunka=true") != std::string::npos;
  /* the correction too is on by default (docs/LIGHT_CORRECTION.md): warn
   * only when the host asked for it */
  const bool asked_correction = opts_s.find("correction_suggest=1") != std::string::npos ||
                                opts_s.find("correction_suggest=true") != std::string::npos ||
                                opts_s.find("correction_lm=lfm") != std::string::npos ||
                                opts_s.find("correction_lm=llm") != std::string::npos;
  if (!ok) {
    if (asked_correction) s->warn += "correction_unavailable: " + why + "; ";
    else if (asked_seibunka) s->warn += "seibunka_unavailable: " + why + "; ";
    correction_.reset();
  } else if (asked_correction && !correction_->CorrectionOn()) {
    s->warn += "correction_unavailable: " + why + "; ";
  } else if (!why.empty() && asked_seibunka) {
    s->warn += "seibunka_unavailable: " + why + "; ";
  }
  if (CorrectionAskedForRetiredLlm(impl_->opt.correction_lm, opts_s)) {
    /* in-process GGUF scoring is retired; n-gram runs, hosts use LLM-Context */
    s->warn += "correction_llm_retired: use llm_context (docs/LLM_INTERFACE.md); n-gram used; ";
  }
}

#endif

int32_t Engine::PoolAsrThreads(int32_t asr_threads) const {
  /* asr_pool_threads > 0: as given. 0 = auto: the cores shared by the pool
   * (N concurrent decodes x T onnxruntime threads must not exceed them;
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

bool Engine::InitCorrection(std::string* why) {
#if !SHERPA_EMBED_ASR_HAS_SHERPA
  *why = "built without sherpa-onnx";
  return false;
#else
  /* the re-decode recognizer (Engine::VerifyRecognizer): created on the first
   * re-decode, so the engine is ready without waiting for a second model load */
  const bool correction = impl_->opt.correction_suggest;
  impl_->verify_wanted = correction;
  impl_->token_chars = LoadTokenChars(impl_->asr_files.tokens);
  CorrectionParams p;
  p.auto_prob = impl_->opt.correction_auto_prob;
  p.suggest_prob = impl_->opt.correction_suggest_prob;
  p.low_logprob = impl_->opt.llm_low_logprob;
  p.lm_min_logprob = impl_->opt.correction_lm_min_logprob;
  p.session_terms = std::max<int32_t>(0, impl_->opt.correction_session_terms);
  /* the character n-gram (an external LLM reads llm_context) */
  p.light_lm = impl_->opt.seibunka_lm.empty() ? ResolveUnder(impl_->root, "configs/seibunka_ngram.bin")
                                              : ResolveUnder(impl_->root, impl_->opt.seibunka_lm);
  p.light_surprisal = impl_->opt.correction_ngram_surprisal;
  p.term_min_count = std::max<int32_t>(1, impl_->opt.correction_term_min_count);
  p.redecode_logprob = impl_->opt.correction_redecode_logprob;
  p.redecode_span = impl_->opt.correction_redecode_span;
  p.span_context = impl_->opt.correction_span_context;
  p.correction = correction;
  p.seibunka = impl_->opt.seibunka;
  p.sb = SeibunkaParamsFrom(impl_->opt, false); /* the n-gram part once it loads (CorrectionRuntime::Init) */
  p.seibunka_dict = ResolveUnder(impl_->root, impl_->opt.seibunka_dict);
  /* "" (the LFM2.5 scorer before it was retired): the n-gram in configs/, as for the correction */
  p.seibunka_lm = p.light_lm;
  p.queue_max = impl_->opt.text_queue_max;
  p.seibunka_ranker = impl_->opt.seibunka_ranker.empty() ? std::string() : ResolveUnder(impl_->root, impl_->opt.seibunka_ranker);
  p.seibunka_ranker_weight = impl_->opt.seibunka_ranker_weight;
  p.seibunka_single_margin = impl_->opt.seibunka_single_margin;
  p.homophone = impl_->opt.homophone_choices;
  p.homophone_params = HomophoneParamsFrom(impl_->opt);
  p.homophone_keep_evidence = impl_->opt.homophone_keep_evidence;
  p.seibunka_keep = impl_->opt.seibunka_keep.empty() ? std::string() : ResolveUnder(impl_->root, impl_->opt.seibunka_keep);
  CorrectionHooks h;
  if (correction) h.redecode = [this](const std::vector<float>& a, const std::string& hw) { return Redecode(a, hw); };
  h.postprocess = [this](const std::string& raw, const std::vector<float>& t, bool cut) {
    const auto w0 = std::chrono::steady_clock::now();
    std::string out = PostprocessText(raw, t, cut);
    stats_text_post_us_ += std::chrono::duration_cast<std::chrono::microseconds>(
                               std::chrono::steady_clock::now() - w0).count();
    return out;
  };
  h.emit = [this](const CorrectionResult& r) { EmitCorrection(r); };
  /* user terms are candidates too (out-of-domain words) */
  h.dictionary_hotwords = impl_->dictionary->Hotwords(impl_->token_chars, impl_->opt.correction_hotword_score);
  h.live_hotwords = [this]() {
    std::lock_guard<std::mutex> lock(impl_->asr_mu);
    return impl_->live_hotwords_corr;
  };
  correction_ = std::make_unique<CorrectionRuntime>();
  std::string err;
  if (!correction_->Init(p, std::move(h), &err)) {
    *why = err;
    impl_->verify_wanted = false;
    return false;
  }
  if (impl_->opt.seibunka && !correction_->SeibunkaOn()) *why = "seibunka: " + correction_->SeibunkaWarning();
  if (correction && !correction_->CorrectionOn()) {
    /* 正文化 runs, but the correction's n-gram did not load */
    *why = (why->empty() ? "" : *why + "; ") + "correction: " + correction_->CorrectionWarning();
    impl_->verify_wanted = false;
  }
  return true;
#endif
}

namespace {
/* Latin / Cyrillic script languages: sentence case and a closing period */
bool CasedLanguage(const std::string& l) {
  static const char* kCased[] = {"en", "de", "fr", "es", "it", "pt", "nl", "sv", "da", "no", "pl", "cs", "ru", "uk"};
  for (const char* c : kCased)
    if (l == c) return true;
  return false;
}
}  // namespace

bool Engine::LoadLanguages() {
  impl_->langs.clear();
  impl_->main_lang = Impl::LangModel{};
  impl_->main_lang.lang = impl_->opt.language;
  impl_->main_lang.sentence_case = impl_->main_lang.period = CasedLanguage(impl_->opt.language);
  const std::string spec = impl_->opt.asr_languages;
  size_t p = 0;
  while (p < spec.size()) {
    size_t e = spec.find(',', p);
    if (e == std::string::npos) e = spec.size();
    const std::string item = TrimAscii(spec.substr(p, e - p));
    p = e + 1;
    const size_t colon = item.find(':');
    if (item.empty() || colon == std::string::npos) continue;
    Impl::LangModel L;
    L.lang = TrimAscii(item.substr(0, colon));
    const std::string dir = ResolveUnder(impl_->root, TrimAscii(item.substr(colon + 1)));
    if (L.lang.empty() || L.lang == impl_->opt.language) continue;
    L.files = FindTransducer(dir); /* the folder's own encoder / decoder / joiner, int8 first */
    if (!L.files.Missing().empty()) {
      SetLastError("asr_languages: no " + L.files.Missing() + " of a transducer model in " + dir + " (" + L.lang + ")", ASR_ERR_NOT_FOUND);
      return false;
    }
    /* the post-processing set: Latin-script languages get sentence case and
     * a period; others (zh, ko, ...) only the spaces tidied */
    L.sentence_case = L.period = CasedLanguage(L.lang);
#if SHERPA_EMBED_ASR_HAS_SHERPA
    DecodeSpec spec;
    spec.threads = impl_->asr_threads;
    spec.native = impl_->opt.asr_native_decode;
    L.rec = AsrRecognizer::Create(L.files, spec);
    if (!L.rec) {
      SetLastError("asr_languages: cannot load the " + L.lang + " model in " + dir);
      return false;
    }
#endif
    impl_->langs.push_back(std::move(L));
  }
  return true;
}

}  // namespace sherpa_embed_asr

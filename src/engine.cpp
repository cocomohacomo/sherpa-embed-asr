/**
 * @file engine.cpp
 * @brief Silero VAD + JA Zipformer simulate-streaming core (Engine).
 *        Options: engine_options.cpp; C ABI: c_api.cpp.
 *
 * Product path is CPU ONNX Runtime. Any other provider fails init.
 */
#include "sherpa_embed_asr/engine.hpp"
#include "error_code.hpp"
#include "path_util.hpp"
#include "sherpa_runtime.hpp"
#include "sherpa_embed_asr/install_root.hpp"
#include "sherpa_embed_asr/config.hpp"
#include "engine_options.hpp"
#include "finalize_split.hpp"
#include "stream_cuts.hpp"
#include "llm_context.hpp"
#include "text_format.hpp"
#include "file_io.hpp"
#include "text_params.hpp"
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

}  // namespace

Engine::Engine() = default;

void Engine::Audit(const char* kind, const std::string& fields) {
  if (!audit_) return;
  /* the stream's offset, not job_.offset: that is the finalizer's own, and the
   * push thread and the pool log too. No %f: it follows the host's locale. */
  const std::string line = std::string("{\"k\":") + JsonQuote(kind) + ",\"offset\":" + FormatFixed(time_offset_, 3) + "," +
                           fields + "}\n";
  std::lock_guard<std::mutex> lock(audit_mu_);
  std::fwrite(line.data(), 1, line.size(), audit_);
  std::fflush(audit_);
}

Engine::~Engine() {
  queue_.Stop();
  if (audit_) {
    std::lock_guard<std::mutex> lock(audit_mu_);
    std::fclose(audit_);
    audit_ = nullptr;
  }
  if (correction_) {
    correction_->Shutdown();
    correction_.reset();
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

bool Engine::LoadLanguages(std::string* warn) {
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
    const SherpaOnnxOfflineRecognizer* r = CreateRecognizer(L.files, spec);
    if (!r) {
      SetLastError("asr_languages: cannot load the " + L.lang + " model in " + dir);
      return false;
    }
    L.rec = std::shared_ptr<const SherpaOnnxOfflineRecognizer>(
        r, [](const SherpaOnnxOfflineRecognizer* x) { SherpaOnnxDestroyOfflineRecognizer(x); });
#endif
    impl_->langs.push_back(std::move(L));
  }
  (void)warn;
  return true;
}

bool Engine::WantTokens() const { return impl_->opt.llm_context || impl_->opt.correction_suggest; }

void Engine::EmitCorrection(const CorrectionResult& r) {
  if (r.normalized) transcript_.SetNormalized(r.session_t0, r.session_t1, r.text, r.channel);
  else if (r.applied) transcript_.ReplaceText(r.session_t0, r.session_t1, r.original, r.text, r.channel);
  sink_.Batch([&](const EventSink::Deliver& deliver) {
    AsrEvent ev{};
    ev.type = r.normalized ? ASR_EVENT_NORMALIZED : ASR_EVENT_CORRECTION;
    ev.text = r.text.c_str();
    ev.raw_text = r.original.c_str();
    ev.turn_index = static_cast<int32_t>(r.id);
    ev.t0_unix = r.t0_unix;
    ev.t1_unix = r.t1_unix;
    ev.channel = r.channel;
    ev.correction_applied = r.applied ? 1 : 0;
    ev.correction_prob = r.prob;
    ev.correction_options = r.options_json.empty() ? nullptr : r.options_json.c_str();
    deliver(ev);
  });
  /* llm_context schema /2: the same change as an llm_update of the final's id */
  if (impl_->opt.llm_context) {
    /* the id travels with the job: a reset (new meeting) while the text
     * worker still has the last finals must not lose their updates */
    const int64_t id = r.llm_id > 0 ? r.llm_id : LlmIdAt(r.t0_unix);
    if (id > 0) {
      if (r.normalized) {
        const std::string edits = r.options_json.empty() ? "{\"applied\":[],\"suggestions\":[]}" : r.options_json;
        EmitLlmUpdate(LlmUpdateJson(id, "normalized", ",\"text\":" + JsonQuote(r.text) + ",\"edits\":" + edits));
      } else {
        /* prob through the JSON number writer: std::to_string follows the
         * host's C locale (a ',' decimal point would break the JSON) */
        EmitLlmUpdate(LlmUpdateJson(id, "correction", ",\"text\":" + JsonQuote(r.text) + ",\"original\":" +
                                                          JsonQuote(r.original) + ",\"applied\":" +
                                                          (r.applied ? "true" : "false") + ",\"prob\":" +
                                                          FormatFixed(r.prob, 4) + ",\"options\":" +
                                                          (r.options_json.empty() ? "[]" : r.options_json)));
      }
    }
  }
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
  } else if (restart_axis_) {
    /* a new meeting (continuous_time): its axis from 0, its t0_unix never
     * before the last meeting's (a file runs ahead of the wall clock) */
    session_epoch_unix_ = std::max(now, session_epoch_unix_ + session_end_);
    time_offset_ = 0.0;
    session_end_ = 0.0;
    restart_axis_ = false;
    impl_->session_audio.Clear(); /* the new meeting's axis */
  } else {
    /* on a whole ms (up: never into the last stream): events carry ms, so
     * the same audio gives the same stream times wherever it starts */
    time_offset_ = std::ceil(std::max(now - session_epoch_unix_, session_end_) * 1000.0 - 1e-6) / 1000.0;
  }
  stream_open_ = true;
  if (impl_->opt.session_audio) {
    impl_->session_audio.SetMaxSeconds(impl_->opt.session_audio_max_hours * 3600.0);
    impl_->session_audio.Begin(time_offset_);
  }
}

void Engine::StampUnix(AsrEvent* ev, double offset) const {
  if (session_epoch_unix_ <= 0.0) return;
  ev->t0_unix = session_epoch_unix_ + offset + ev->t0_sec;
  ev->t1_unix = session_epoch_unix_ + offset + ev->t1_sec;
  const double shift = HostShift(offset);
  ev->t0_sec += shift;
  ev->t1_sec += shift;
  ev->speech_t0_sec += shift;
  ev->speech_t1_sec += shift;
}

double Engine::HostShift(double stream_offset) const {
  return impl_ && impl_->opt.continuous_time ? stream_offset : 0.0;
}

double Engine::ToSession(double host_t) const {
  return impl_ && impl_->opt.continuous_time ? host_t : host_t + time_offset_;
}

void Engine::SetLastError(std::string message) {
  const int32_t code = message.empty() ? ASR_OK : TakeErrorCode();
  SetLastError(std::move(message), code);
}

void Engine::SetLastError(std::string message, int32_t code) {
  ClearErrorCode();
  std::lock_guard<std::mutex> lock(error_mu_);
  last_error_ = std::move(message);
  last_error_code_ = code;
}

int32_t Engine::LastErrorCode() const {
  std::lock_guard<std::mutex> lock(error_mu_);
  return last_error_code_;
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
  [[maybe_unused]] const auto init_t0 = std::chrono::steady_clock::now();
  [[maybe_unused]] auto since = [](std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
  };
  ready_ = false;
  init_warnings_.clear();
  if (std::string why; !PrepareSherpaRuntime(&why)) {
    SetLastError(why, ASR_ERR_INTERNAL);
    return false;
  }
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
  if (const std::string bad = OptionRangeError(impl_->opt, config); !bad.empty()) {
    SetLastError("invalid options: " + bad, ASR_ERR_INVALID_ARGUMENT);
    return false;
  }
  if (audit_) {
    std::fclose(audit_);
    audit_ = nullptr;
  }
  std::string audit_warn;
  if (!impl_->opt.audit_log.empty()) {
    /* decisions with the finals' text: owner-only (file_io), any UTF-8 path */
    std::string aerr;
    audit_ = OpenPrivateFile(impl_->opt.audit_log, &aerr);
    if (!audit_) audit_warn = "audit_log: " + aerr + "; ";
  }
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
                              p.before.get());
      },
      [this](FinalJob& job) {
        auto lock = WorkLock();
        job_.offset = job.time_offset;
        job_.channel = job.channel;
        job_.lost_head_sec = job.lost_head_sec;
        FinalizeAudio(*job.audio, job.audio_t0, job.speech_t0, job.speech_t1, job.cut_end, job.pre.get(),
                      job.cut_start, job.before.get());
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
  /* the ASR model: the named files, else the folder's own (another
   * sherpa-onnx transducer drops in by model_dir alone; asr_model.hpp) */
  TransducerFiles wanted;
  wanted.encoder = config.encoder_path ? R(config.encoder_path) : SchemaDefault("encoder");
  wanted.decoder = config.decoder_path ? R(config.decoder_path) : SchemaDefault("decoder");
  wanted.joiner = config.joiner_path ? R(config.joiner_path) : SchemaDefault("joiner");
  wanted.tokens = config.tokens_path ? R(config.tokens_path) : SchemaDefault("tokens");
  impl_->asr_files = FindTransducer(impl_->model_dir, wanted);
  impl_->provider = (config.provider && config.provider[0] != '\0') ? config.provider : kDefaultProvider;
  impl_->rtf_warn = config.rtf_warn_threshold > 0.f ? config.rtf_warn_threshold : 1.2f;
  const float max_speech = config.max_speech_sec > 0.f ? config.max_speech_sec : 20.f;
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
  std::string warn = audit_warn;
  /* a named file that is not there: the folder's own one is used — say so */
  for (const auto& [want, got] : {std::pair{&wanted.encoder, &impl_->asr_files.encoder},
                                  std::pair{&wanted.decoder, &impl_->asr_files.decoder},
                                  std::pair{&wanted.joiner, &impl_->asr_files.joiner}})
    if (FsPath(*got).filename() != FsPath(*want).filename())
      warn += "asr_model_file: " + FsPath(*want).filename().u8string() + " not found, using " +
              FsPath(*got).filename().u8string() + "; ";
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
    auto dict = std::make_shared<TermDictionaryNative>();
    if (!dict->Load(R(impl_->opt.dictionary), &derr)) {
      warn += "dictionary_failed: " + derr + "; ";
    } else {
      if (impl_->opt.hotwords_score > 0.f)
        impl_->hotwords = dict->Hotwords(LoadTokenChars(impl_->asr_files.tokens), impl_->opt.hotwords_score);
      impl_->dictionary = std::move(dict);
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
    vp.store = UserPath(impl_->opt.voiceprint_store); /* relative: under the user folder */
    vp.calibration = impl_->opt.voiceprint_calibration;
    vp.policy = impl_->opt.voiceprint_policy.empty() ? "strict"
                                                     : impl_->opt.voiceprint_policy;
    vp.pin_identified = impl_->opt.voiceprint_pin_identified;
    vp.link_unverified = impl_->opt.voiceprint_link_unverified;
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
        diarizer_ = std::make_unique<IdentifyingClusterer>(dopt, vp, &warn);
      } catch (const std::exception& exc) {
        warn += std::string("voiceprint_failed: ") + exc.what() + "; ";
        diarizer_ = std::make_unique<OnlineSpeakerClusterer>(dopt);
      }
    } else {
      diarizer_ = std::make_unique<OnlineSpeakerClusterer>(dopt);
    }
    diarizer_->SetDeferSoftCap(true); /* merge after retraction (FinalizeAudio) */
    diarizer_->SetDeferred(impl_->opt.diarization_deferred, impl_->opt.diarization_deferred_margin,
                           impl_->opt.diarization_deferred_far);
    /* loaded below, in parallel with the recognizer */
  } else {
    diarizer_.reset();
  }

#if !SHERPA_EMBED_ASR_HAS_SHERPA
  SetLastError("Built without sherpa-onnx (SHERPA_EMBED_ASR_HAS_SHERPA=0). "
                "Install sherpa-onnx C API and rebuild, or use the Python harness.", ASR_ERR_UNSUPPORTED);
  return false;
#else
  /* Native desktop builds parallelize startup. Browser WASM builds without
   * pthread support must not construct std::thread: Emscripten may throw
   * std::system_error(resource unavailable), aborting ASR initialization.
   * Run optional model/table initialization inline in WASM instead. */
  std::string dia_warn, text_why;
  bool text_ok = false;
  const bool want_text = impl_->opt.correction_suggest || impl_->opt.seibunka;
#if defined(__EMSCRIPTEN__)
  if (diarizer_) {
    const auto t0 = std::chrono::steady_clock::now();
    try {
      diarizer_->LoadModels(&dia_warn);
    } catch (const std::exception& e) {
      dia_warn += std::string("diarization_models_failed: ") + e.what() + "; ";
    }
    init_dia_sec_ = since(t0);
  }
  if (want_text) {
    const auto t0 = std::chrono::steady_clock::now();
    try {
      text_ok = InitCorrection(&text_why);
    } catch (const std::exception& e) {
      text_ok = false;
      text_why = e.what();
    }
    init_text_sec_ = since(t0);
  }
#else
  std::thread dia_thread, text_thread;
  /* before either thread exists: if starting the second throws, the first
   * is joined (a joinable std::thread destroyed would terminate) */
  struct Joiner {
    std::thread* a;
    std::thread* b;
    ~Joiner() {
      if (a->joinable()) a->join();
      if (b->joinable()) b->join();
    }
  } joiner{&dia_thread, &text_thread};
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
    text_thread = std::thread([this, &text_ok, &text_why, since] {
      const auto t0 = std::chrono::steady_clock::now();
      try {
        text_ok = InitCorrection(&text_why);
      } catch (const std::exception& e) {
        text_ok = false;
        text_why = e.what();
      }
      init_text_sec_ = since(t0);
    });
  }
#endif
  auto try_create = [&](const std::string& provider) -> bool {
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
    vad_config.silero_vad.max_speech_duration = max_speech;
    vad_config.silero_vad.window_size = kVadWindow;
    vad_config.sample_rate = kSampleRate;
    vad_config.num_threads = 1;
    vad_config.debug = config.debug ? 1 : 0;
    vad_config.provider = "cpu";
    impl_->vad_config = vad_config;
    impl_->vad_buffer_sec = std::max(30.f, max_speech + 10.f);
    if (!impl_->InitChannel(impl_->Ch(0))) { /* channel 0: the single-channel path */
      SetLastError("Failed to create Silero VAD: " + impl_->vad_path + ModelPathHint(impl_->vad_path));
      return false;
    }
    /* python: num_threads=1 when workers > 1 — N concurrent decodes with
     * spinning ORT threads would oversubscribe the cores
     * (docs/CPU_OVERSUBSCRIPTION.md) */
    const int32_t asr_threads = config.num_threads_asr > 0 ? config.num_threads_asr : 2;
    impl_->asr_threads = pool_size_ > 1 ? PoolAsrThreads(asr_threads) : asr_threads;
    impl_->asr_debug = config.debug != 0;
    if (impl_->recognizer) SherpaOnnxDestroyOfflineRecognizer(impl_->recognizer);
    /* modified_beam_search by default (asr_beam_search): live hotwords /
     * edit_final learning apply on the next decode with no background rebuild
     * (sherpa cannot switch a made recognizer from greedy). greedy_search
     * otherwise, unless the dictionary already gives hotwords. */
    impl_->recognizer = impl_->CreateAsr(provider, impl_->opt.asr_beam_search || !impl_->hotwords.empty());
    if (!impl_->recognizer) {
      SetLastError("Failed to create OfflineRecognizer with provider=" + provider);
      return false;
    }
    return true;
  };
  const std::string base = ProviderBase(impl_->provider);
  const auto asr_t0 = std::chrono::steady_clock::now();
  /* OpenVINO is not a product provider. The AsrConfig fields stay so the
   * struct layout does not move; a non-cpu value fails init. */
  if (base != "cpu") {
    SetLastError("provider must be cpu; OpenVINO is not on the product path (" + impl_->provider + ")", ASR_ERR_UNSUPPORTED);
    return false;
  }
  if (!try_create("cpu")) return false;
  impl_->provider_used = "cpu";
  stats_.provider_used = impl_->provider_used;
  {
    std::lock_guard<std::mutex> lock(impl_->asr_mu);
    impl_->asr_provider = impl_->provider_used;
    impl_->asr_beam = impl_->opt.asr_beam_search || !impl_->hotwords.empty();
    impl_->dict_hotwords = impl_->hotwords;
    impl_->asr = std::shared_ptr<const SherpaOnnxOfflineRecognizer>(
        impl_->recognizer, [](const SherpaOnnxOfflineRecognizer* r) { SherpaOnnxDestroyOfflineRecognizer(r); });
    impl_->recognizer = nullptr;
  }
  if (!LoadLanguages(&warn)) return false;
  init_asr_sec_ = since(asr_t0);
#if !defined(__EMSCRIPTEN__)
  if (dia_thread.joinable()) dia_thread.join();
  if (text_thread.joinable()) text_thread.join();
#endif
  warn += dia_warn;
  if (want_text) {
    /* before the warnings are published: correction_unavailable is one.
     * 正文化 is on by default: when its n-gram / table is missing
     * it stays off quietly, unless the host asked for it (seibunka=1). */
    const std::string opts_s(options);
    const bool asked_seibunka = opts_s.find("seibunka=1") != std::string::npos ||
                                opts_s.find("seibunka=true") != std::string::npos;
    /* the correction too is on by default (docs/LIGHT_CORRECTION.md): warn
     * only when the host asked for it */
    const bool asked_correction = opts_s.find("correction_suggest=1") != std::string::npos ||
                                  opts_s.find("correction_suggest=true") != std::string::npos ||
                                  opts_s.find("correction_lm=lfm") != std::string::npos ||
                                  opts_s.find("correction_lm=llm") != std::string::npos;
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
    if (CorrectionAskedForRetiredLlm(impl_->opt.correction_lm, opts_s)) {
      /* in-process GGUF scoring is retired; n-gram runs, hosts use LLM-Context */
      warn += "correction_llm_retired: use llm_context (docs/LLM_INTERFACE.md); n-gram used; ";
    }
  }
  /* In-process polish is retired. ASR_EVENT_POLISHED stays reserved;
   * asr_polish_* are no-ops (c_api.cpp). */
  if (config.polish_level != ASR_POLISH_OFF) {
    warn += "polish_retired: use llm_context (docs/LLM_INTERFACE.md); ";
  }
  {
    std::string msg;
    if (!unknown.empty()) msg = "unknown options ignored: " + unknown;
    if (!warn.empty()) msg += (msg.empty() ? "" : " | ") + warn;
    SetLastError(std::move(msg), ASR_OK); /* created: what is left are warnings */
    init_warnings_ = warn;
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
    out.relabel_record_forced = diarizer_->RelabelRecordForced();
    out.relabel_consensus_candidate_forced = diarizer_->RelabelConsensusCandidateForced();
    out.relabel_consensus_skipped = diarizer_->RelabelConsensusSkipped();
  }
#if SHERPA_EMBED_ASR_HAS_SHERPA
  out.pool_asr_threads = impl_ && pool_size_ > 0 ? impl_->asr_threads : 0;
#endif
  out.language_decodes = stats_language_decodes_;
  out.head_restores = stats_head_restores_;
  out.punctuation_wall_sec += static_cast<double>(stats_text_post_us_.load()) / 1e6;
  out.input_repaired = stats_input_repaired_;
  out.vad_zero_padded = stats_vad_zero_padded_;
  out.span_head_lost = stats_span_head_lost_;
  out.mix_cancelled = stats_mix_cancelled_;
  out.session_audio_dropped = impl_->session_audio.Dropped();
  if (correction_) {
    out.correction_pending = correction_->Pending();
    out.correction_applied = correction_->Applied();
    out.correction_suggested = correction_->Suggested();
    out.correction_wall_sec = correction_->WallSec();
    out.seibunka_normalized = correction_->Normalized();
    out.correction_cpu_sec = correction_->CpuSec();
    out.seibunka_active = correction_->SeibunkaOn() ? 1 : 0;
    out.seibunka_ranker = std::string(correction_->SeibunkaScorer()) == "ngram+ranker" ? 1 : 0;
    out.correction_active = correction_->CorrectionOn() ? 1 : 0;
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
  out.continuous_time = impl_ && impl_->opt.continuous_time ? 1 : 0;
  out.stream_offset_sec = time_offset_;
  out.punct_model = impl_->opt.punctuation == 2 ? (impl_->punct.Loaded() ? impl_->punct.Kind() : "rule")
                    : impl_->opt.punctuation == 1 ? "rule" : "off";
  return out;
}

void Engine::PublishStats() {
  std::lock_guard<std::mutex> g(stats_mu_);
  published_ = stats_;
  speakers_pub_ = diarizer_ ? diarizer_->SpeakerCount() : 0;
}

bool Engine::ExportTranscript(const std::string& fmt, std::string* out) const {
  auto lock = WorkLock();
  return transcript_.Export(fmt, out);
}

int32_t Engine::InputModeError(const std::string& mode) const {
  if (mode != "mix" && mode != "separate" && mode != "array" && mode != "auto") return ASR_ERR_INVALID_ARGUMENT;
  /* the open stream's channels are set up (or held, auto) for its mode */
  const bool open = stream_open_ || impl_->separate || !impl_->auto_buf.empty();
  return open && mode != impl_->opt.input_mode ? ASR_ERR_BUSY : ASR_OK;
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
      SetLastError("set_options: '" + key + "' cannot change at run time", ASR_ERR_UNSUPPORTED);
      return false;
    }
    if (key == "input_mode") {
      const std::string mode = TrimAscii(item.substr(item.find('=') + 1));
      if (const int32_t code = InputModeError(mode)) {
        SetLastError(code == ASR_ERR_BUSY ? "set_options: input_mode changes between streams; flush or reset first"
                                          : "set_options: input_mode is mix, separate, array or auto, not '" + mode + "'",
                     code);
        return false;
      }
    }
  }
  std::string unknown;
  std::lock_guard<std::mutex> lock(impl_->audio_stats_mu); /* input_mode is read by LlmSessionJson */
  ParseOptions(text.c_str(), &impl_->opt, &unknown);
  return true;
}

std::string Engine::LlmSessionJson() const {
  if (!impl_) return {};
  std::string name = impl_->model_dir;
  while (!name.empty() && (name.back() == '/' || name.back() == '\\')) name.pop_back();
  const size_t cut = name.find_last_of("/\\");
  if (cut != std::string::npos) name = name.substr(cut + 1);
  /* schema /2: what the session knows now (the host may ask again any time) */
  auto list = [](const std::vector<std::string>& v) {
    std::string o = "[";
    for (size_t i = 0; i < v.size(); ++i) o += (i ? "," : "") + JsonQuote(v[i]);
    return o + "]";
  };
  std::vector<std::string> live;
  std::shared_ptr<const TermDictionaryNative> dict_ref;
  {
    std::lock_guard<std::mutex> lock(impl_->asr_mu);
    dict_ref = impl_->dictionary;
#if SHERPA_EMBED_ASR_HAS_SHERPA
    live = impl_->live_terms;
#endif
  }
  std::vector<std::string> session_terms;
  bool seibunka = false, correction = false;
  if (correction_) {
    session_terms = correction_->SessionTerms();
    seibunka = correction_->SeibunkaOn();
    correction = correction_->CorrectionOn();
  }
  int32_t channels = 1;
  std::string mode, configured;
  {
    std::lock_guard<std::mutex> lock(impl_->audio_stats_mu);
    configured = impl_->opt.input_mode;
    channels = impl_->input_channels;
    mode = impl_->input_mode_used ? impl_->input_mode_used : "";
  }
  std::string extra = ",\"library_version\":" + JsonQuote(asr_version()) + ",\"live_hotwords\":" + list(live) +
                      ",\"session_terms\":" + list(session_terms) + ",\"speakers\":" + SpeakersJson() +
                      ",\"input\":{\"channels\":" + std::to_string(channels) + ",\"mode\":" +
                      (mode.empty() ? std::string("null") : JsonQuote(mode)) + ",\"configured\":" +
                      JsonQuote(configured) + "}" + ",\"text_processing\":{\"seibunka\":" +
                      (seibunka ? "true" : "false") + ",\"correction\":" + (correction ? "true" : "false") +
                      ",\"punctuation\":" +
                      JsonQuote(impl_->opt.punctuation == 2 ? "model" : (impl_->opt.punctuation == 1 ? "rule" : "off")) +
                      ",\"diarization\":" + (diarizer_ ? "true" : "false") + "}";
  return sherpa_embed_asr::LlmSessionJson("ja", name, dict_ref.get(), kSampleRate, extra);
}

}  // namespace sherpa_embed_asr

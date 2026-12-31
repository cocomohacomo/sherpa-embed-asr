/**
 * @file engine.cpp
 * @brief Silero VAD + JA Zipformer simulate-streaming core (Engine).
 *        Start: engine_init.cpp; options: engine_options.cpp; C ABI: c_api.cpp.
 *
 * Product path is CPU ONNX Runtime. Any other provider fails init.
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>

#include "engine_impl.hpp"
#include "error_code.hpp"
#include "llm_context.hpp"
#include "text_format.hpp"

namespace sherpa_embed_asr {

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
    impl_->verify_recognizer.reset();
  }
#endif
}

bool Engine::InCallback() const { return sink_.InCallback(); }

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

void Engine::SetDiarizationSoftCap(int32_t max_prototypes) {
  auto lock = WorkLock();
  if (!diarizer_) {
    DiarizationOptions dopt;
    dopt.sample_rate = kSampleRate;
    diarizer_ = std::make_unique<OnlineSpeakerClusterer>(dopt);
  }
  diarizer_->SetSoftCap(max_prototypes);
  /* SetDiarizationSoftCap can lazily create the clusterer. Publish that
   * state so a concurrent StatsSnapshot try-lock miss does not report the
   * pre-creation diarization_active value indefinitely. */
  PublishStats();
}

int32_t Engine::DiarizationSpeakerCount() const {
  std::unique_lock<std::recursive_mutex> lk(work_mu_, std::try_to_lock);
  if (lk.owns_lock()) return diarizer_ ? diarizer_->SpeakerCount() : 0;
  std::lock_guard<std::mutex> g(stats_mu_); /* the worker is inside a final */
  return speakers_pub_;
}

/* the diarizer's own counters: atomics, read live also while the worker is busy
 * (a reader must not see them go back) */
static void DiarizerCounters(const OnlineSpeakerClusterer& d, EngineStats* out) {
  out->embed_calls = d.EmbedCalls();
  out->embed_cache_hits = d.EmbedCacheHits();
  out->seg_calls = d.SegCalls();
  out->seg_skips = d.SegSkips();
  out->relabel_record_forced = d.RelabelRecordForced();
  out->relabel_consensus_candidate_forced = d.RelabelConsensusCandidateForced();
  out->relabel_consensus_skipped = d.RelabelConsensusSkipped();
}

EngineStats Engine::StatsSnapshot() const {
  EngineStats out;
  AudioConditioningStats conditioning;
  bool have_conditioning = false;
  /* Keep WorkLock for the complete lifetime of every diarizer_ read. A
   * try-lock miss uses the last published snapshot and must not inspect the
   * mutable unique_ptr while the worker may create/reset it. */
  std::unique_lock<std::recursive_mutex> work_lock(work_mu_, std::try_to_lock);
  if (work_lock.owns_lock()) {
    out = stats_;
    out.diarization_active = diarizer_ ? 1 : 0;
    if (impl_ && !impl_->channels.empty() && impl_->Ch(0).conditioner.Enabled()) {
      std::lock_guard<std::mutex> lock(impl_->audio_stats_mu);
      conditioning = impl_->Ch(0).audio_stats;
      have_conditioning = true;
    }
    if (diarizer_) DiarizerCounters(*diarizer_, &out);
  } else {
    std::lock_guard<std::mutex> g(stats_mu_);
    out = published_;
    if (diarizer_pub_) DiarizerCounters(*diarizer_pub_, &out); /* atomics: live, as when idle */
  }
  /* Do not keep WorkLock while collecting independent atomic counters below. */
  if (work_lock.owns_lock()) work_lock.unlock();
#if SHERPA_EMBED_ASR_HAS_SHERPA
  out.pool_asr_threads = impl_ && pool_size_ > 0 ? impl_->asr_threads : 0;
#endif
  out.language_decodes = stats_language_decodes_;
  out.head_restores = stats_head_restores_;
  out.punctuation_wall_sec += static_cast<double>(stats_text_post_us_.load()) / 1e6;
  out.input_repaired = stats_input_repaired_;
  out.vad_zero_padded = stats_vad_zero_padded_;
  out.vad_skipped_sec = static_cast<double>(stats_vad_skipped_) / kSampleRate;
  out.span_head_lost = stats_span_head_lost_;
  out.mix_cancelled = stats_mix_cancelled_;
  if (impl_) out.session_audio_dropped = impl_->session_audio.Dropped();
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
  /* diarization_active was captured while WorkLock was held (or from the
   * published speaker snapshot on contention). */
  if (have_conditioning) {
    out.audio_conditioning = 1;
    out.audio_gain_db = conditioning.gain_db;
    out.audio_speech_dbfs = conditioning.speech_dbfs;
    out.audio_noise_dbfs = conditioning.noise_dbfs;
    out.audio_hum_hz = conditioning.hum_hz;
    out.audio_clipped = conditioning.clipped;
  }
  if (impl_) {
    std::lock_guard<std::mutex> lock(impl_->audio_stats_mu);
    out.input_channels = impl_->input_channels;
    out.input_inverted = impl_->input_inverted;
    out.input_sample_rate = impl_->input_rate;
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
  out.punct_model = !impl_ ? "off" : impl_->opt.punctuation == 2 ? (impl_->punct.Loaded() ? impl_->punct.Kind() : "rule")
                    : impl_->opt.punctuation == 1 ? "rule" : "off";
  return out;
}

void Engine::PublishStats() {
  /* Establish the same lock order as readers: WorkLock, then audio_stats_mu_,
   * then stats_mu_. The published snapshot must include conditioning too:
   * a contended StatsSnapshot must not lose that field while the worker runs. */
  std::lock_guard<std::recursive_mutex> work(work_mu_);
  EngineStats snapshot = stats_;
  snapshot.diarization_active = diarizer_ ? 1 : 0;
  const int32_t speakers = diarizer_ ? diarizer_->SpeakerCount() : 0;
  if (impl_ && !impl_->channels.empty() && impl_->Ch(0).conditioner.Enabled()) {
    AudioConditioningStats a;
    {
      std::lock_guard<std::mutex> audio(impl_->audio_stats_mu);
      a = impl_->Ch(0).audio_stats;
    }
    snapshot.audio_conditioning = 1;
    snapshot.audio_gain_db = a.gain_db;
    snapshot.audio_speech_dbfs = a.speech_dbfs;
    snapshot.audio_noise_dbfs = a.noise_dbfs;
    snapshot.audio_hum_hz = a.hum_hz;
    snapshot.audio_clipped = a.clipped;
  }
  std::lock_guard<std::mutex> g(stats_mu_);
  published_ = snapshot;
  diarizer_pub_ = diarizer_.get();
  speakers_pub_ = speakers;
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
    if (key == "input_sample_rate") {
      double rate = 0.0;
      if (!ParseNumber(TrimAscii(item.substr(item.find('=') + 1)), &rate)) rate = -1.0;
      const int32_t hz = rate >= 0.0 && rate <= InputResampler::kMaxRate && rate == std::floor(rate)
                             ? static_cast<int32_t>(rate) : -1;
      if (const int32_t code = InputRateError(hz)) {
        SetLastError(code == ASR_ERR_BUSY ? "set_options: input_sample_rate changes between streams; flush or reset first"
                                          : "set_options: input_sample_rate is 0 (the config's) or 1000..768000 Hz",
                     code);
        return false;
      }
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
  return SetInputRate(impl_->opt.input_sample_rate);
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

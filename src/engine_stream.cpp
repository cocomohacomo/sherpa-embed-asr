/**
 * @file engine_stream.cpp
 * @brief Engine: VAD feed, partial decodes, early / turn / sentence commits, forced VAD cuts, flush and reset.
 */
#include "engine_impl.hpp"

namespace sherpa_embed_asr {

void Engine::DecodePartial(const std::vector<float>& pcm, double t0, double t1, int64_t origin) {
  if (pcm.empty()) return;
  double wall = 0.0;
  std::vector<float> times;
  const std::string text = RunAsr(pcm.data(), static_cast<int32_t>(pcm.size()), &wall, &times, nullptr, true);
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
  StampUnix(&ev, time_offset_);
  Emit(ev);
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
    job_offset_ = time_offset_;
    FinalizeAudio(audio, pad_start / sr, core_start / sr, speech_t1, cut_end);
    return;
  }
  if (audio.empty()) return;
  FinalJob job;
  job.audio = std::make_shared<const std::vector<float>>(std::move(audio));
  job.audio_t0 = pad_start / sr;
  job.speech_t0 = core_start / sr;
  job.speech_t1 = speech_t1;
  job.cut_end = cut_end;
  job.time_offset = time_offset_;
  /* asr_unit=piece with diarization decodes per speaker piece: no whole decode */
  queue_.Submit(std::move(job), impl_->opt.segment_decode || !diarizer_);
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
  const QuietFrame q = FindQuietFrame(audio, frame, impl_->opt.early_commit_quiet_db, impl_->opt.early_commit_quiet_rel);
  if (q.frame < 0) return;
  const int32_t kmin = q.frame;
  const bool quiet = q.quiet;
  const double factor = impl_->opt.early_commit_force_factor;
  const bool forced = factor > 0 && end - start >= static_cast<int64_t>(factor * limit * sr);
  if (!quiet && !forced) return;
  const int64_t cut = lo + static_cast<int64_t>(kmin) * frame + frame / 2;
  FinalizeSpan(start, cut, TakePreroll(start), cut, nullptr, true);
  impl_->committed = cut;
  impl_->buffer_start = cut;
  impl_->partial_t0 = cut / sr;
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
}

void Engine::MaybeSentenceCommit(int64_t end) {
  if (!impl_->opt.sentence_commit || !impl_->punct.Loaded() || impl_->opt.punctuation != 2) return;
  if (impl_->partial_origin < 0 || impl_->partial_origin != impl_->buffer_start) return;
  const double sr = kSampleRate;
  const int64_t start = std::max(impl_->buffer_start, impl_->committed);
  if (end - start < static_cast<int64_t>(impl_->opt.sentence_commit_min_sec * sr)) return;
  const int64_t guard = static_cast<int64_t>(impl_->opt.sentence_commit_guard_sec * sr);
  SentenceGapParams gp;
  gp.gap_sec = impl_->opt.sentence_commit_gap_sec;
  gp.min_logodds = impl_->opt.sentence_commit_logodds;
  gp.min_evidence = impl_->opt.sentence_commit_min_evidence;
  int64_t best_lo = -1, best_hi = -1;
  if (!FindSentenceGap(impl_->partial_chars, impl_->partial_times, impl_->partial_origin, start, end - guard, sr, gp,
                       [&](const std::u32string& text, int32_t* evidence) {
                         return impl_->punct.EndProb(text, evidence);
                       },
                       &best_lo, &best_hi))
    return;
  const std::vector<float> seg = impl_->ring.Slice(best_lo, best_hi);
  const int32_t frame = static_cast<int32_t>(0.02 * sr);
  const int32_t kmin = LowestEnergyFrame(seg, frame);
  const int64_t cut = kmin < 0 ? (best_lo + best_hi) / 2 : best_lo + static_cast<int64_t>(kmin) * frame + frame / 2;
  FinalizeSpan(start, cut, TakePreroll(start), cut, nullptr);
  impl_->committed = cut;
  impl_->buffer_start = cut;
  impl_->partial_t0 = cut / sr;
  impl_->partial_origin = -1;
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
  if (!stream_open_) OpenStream(num_samples);
  const double sr = kSampleRate;
  if (impl_->conditioner.Enabled() && impl_->vad_split) {
    /* ASR and diarization: high-pass only; the VAD: + gain (+ its high-pass) */
    impl_->conditioned.resize(static_cast<size_t>(num_samples));
    impl_->vad_feed.resize(static_cast<size_t>(num_samples));
    impl_->conditioner.ProcessSplit(samples, impl_->conditioned.data(), impl_->vad_feed.data(),
                                    static_cast<size_t>(num_samples));
    samples = impl_->conditioned.data();
    impl_->vad_pending.insert(impl_->vad_pending.end(), impl_->vad_feed.begin(), impl_->vad_feed.end());
    std::lock_guard<std::mutex> lock(impl_->audio_stats_mu);
    impl_->audio_stats = impl_->conditioner.Stats();
  } else if (impl_->conditioner.Enabled()) {
    /* high-pass + gain for clearly quiet speech, in place on a copy (the
     * caller's buffer is const): VAD, ASR and diarization all hear it */
    impl_->conditioned.assign(samples, samples + num_samples);
    impl_->conditioner.Process(impl_->conditioned.data(), impl_->conditioned.size());
    samples = impl_->conditioned.data();
    std::lock_guard<std::mutex> lock(impl_->audio_stats_mu);
    impl_->audio_stats = impl_->conditioner.Stats();
  }
  if (impl_->conditioner.Enabled() && impl_->opt.vad_energy_check) {
    const int64_t at = impl_->ring.End();
    for (const auto& f : impl_->conditioner.FrameLog())
      impl_->energy.emplace_back(at + static_cast<int64_t>(f.first) + 1, f.second);
  }
  impl_->ring.Append(samples, num_samples);
  const int64_t end = impl_->ring.End();
  while (!impl_->energy.empty() && impl_->energy.front().first < impl_->ring.Start()) impl_->energy.pop_front();
  size_t vad_used = 0; /* split mode: consumed from vad_pending */
  while (impl_->vad_fed + kVadWindow <= end) {
    if (impl_->vad_split && impl_->conditioner.Enabled()) {
      SherpaOnnxVoiceActivityDetectorAcceptWaveform(impl_->vad, impl_->vad_pending.data() + vad_used, kVadWindow);
      vad_used += kVadWindow;
    } else {
      const std::vector<float> win = impl_->ring.Slice(impl_->vad_fed, impl_->vad_fed + kVadWindow);
      SherpaOnnxVoiceActivityDetectorAcceptWaveform(impl_->vad, win.data(), kVadWindow);
    }
    const bool detected = SherpaOnnxVoiceActivityDetectorDetected(impl_->vad) != 0;
    if (!impl_->speech_started && detected) {
      impl_->speech_started = true;
      impl_->partial_t0 = impl_->vad_fed / sr;
      impl_->partial_clock = std::chrono::steady_clock::time_point{};
    }
    impl_->vad_fed += kVadWindow;
    LimitVadSegment(detected);
  }
  if (vad_used) impl_->vad_pending.erase(impl_->vad_pending.begin(), impl_->vad_pending.begin() + static_cast<std::ptrdiff_t>(vad_used));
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
    bool keep = true;
    if (core_end > core_start && impl_->opt.vad_energy_check)
      keep = EnergyCheckSpan(core_start, core_end, !forced, fallback != nullptr && pad_start < core_start,
                             pad_start, pad_end);
    if (core_end > core_start && keep) {
      FinalizeSpan(core_start, core_end, pad_start, pad_end, fallback);
      impl_->last_span_end = pad_end;
    }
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

bool Engine::EnergyCheckSpan(int64_t core_start, int64_t core_end, bool tail, bool onset,
                             int64_t& pad_start, int64_t& pad_end) {
  const auto& en = impl_->energy;
  if (!impl_->conditioner.Enabled() || en.empty()) return true;
  const int64_t block = static_cast<int64_t>(0.01 * kSampleRate);
  const double floor_db = impl_->conditioner.Stats().noise_dbfs;
  /* 1. the VAD fired on the noise floor: no 10 ms block clearly above it */
  float peak = -200.f;
  for (const auto& f : en)
    if (f.first > core_start && f.first - block < core_end) peak = std::max(peak, f.second);
  if (peak > -199.f && peak < floor_db + impl_->opt.vad_energy_drop_db) {
    ++impl_->energy_dropped;
    return false;
  }
  const double hold = floor_db + impl_->opt.vad_energy_hold_db;
  const int64_t ext = static_cast<int64_t>(std::max(0.0, impl_->opt.vad_energy_ext_sec) * kSampleRate);
  const int64_t margin = static_cast<int64_t>(0.1 * kSampleRate);
  /* 2. the energy goes on past the VAD end: keep it (only audio the ring
   *    already holds, so no added latency) */
  if (tail && ext > 0) {
    int64_t t = -1;
    for (const auto& f : en) {
      if (f.first - block < core_end) continue;
      if (f.first > core_end + ext || f.second < hold) break;
      t = f.first;
    }
    if (t > 0) pad_end = std::max(pad_end, t + margin);
  }
  /* 3. the energy starts before the VAD start: include the onset */
  if (onset && ext > 0) {
    int64_t s = -1;
    for (auto it = en.rbegin(); it != en.rend(); ++it) {
      if (it->first > core_start) continue;
      if (it->first < core_start - ext || it->second < hold) break;
      s = it->first - block;
    }
    const int64_t lo = std::max({impl_->ring.Start(), impl_->last_span_end, impl_->committed});
    if (s >= 0) pad_start = std::max(lo, std::min(pad_start, s - margin));
  }
  return true;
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
  /* the text worker: every final's 正文 / correction is out (and in the
   * transcript) before Flush returns, so an export right after is complete.
   * Bounded: LFM on a slow CPU may lag; its events then still arrive later. */
  if (correction_ && impl_->opt.flush_text_timeout_sec > 0.0) correction_->WaitFor(impl_->opt.flush_text_timeout_sec);
  if (diarizer_) {
    auto lock = WorkLock();
    EmitTurns(impl_->merger.CloseOpen());
    if (impl_->opt.relabel_on_flush) Relabel();
  }
  return Reset() && ok;
}

bool Engine::Reset() {
  if (!impl_) return false;
  Drain(); /* python reset: drain, or replace a failed back-end */
  queue_.ClearError();
  auto lock = WorkLock();
  /* the next stream starts after this one on the session axis (A3) */
  if (stream_open_) {
    session_end_ = std::max(session_end_, time_offset_ + static_cast<double>(impl_->vad_fed) / kSampleRate);
    stream_open_ = false;
  }
  static_cast<StreamState&>(*impl_) = StreamState{};
  impl_->ring.Clear();
  impl_->vad_pending.clear(); /* vad_fed restarts at 0 with the ring */
  impl_->energy.clear();
  /* the conditioner keeps its levels across streams (Flush ends a stream; the
   * input is usually the same microphone, and the gain re-adapts in ~2 s
   * when it is not) */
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

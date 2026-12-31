/**
 * @file engine_stream.cpp
 * @brief Engine: VAD feed, partial decodes, early / turn / sentence commits, forced VAD cuts, flush and reset.
 */
#include "engine_impl.hpp"
#include "error_code.hpp"
#include "text_format.hpp"

namespace sherpa_embed_asr {

void Engine::DecodePartial(ChannelState& ch, const float* pcm, size_t n, double t0, double t1, int64_t origin) {
  if (!pcm || n == 0) return;
  double wall = 0.0;
  std::vector<float> times;
  std::string lang;
  const std::string text = RunAsr(pcm, static_cast<int32_t>(n), &wall, &times, nullptr, true, &lang);
  /* tokens for sentence commit (python _run_asr_tokens / _set_partial_tokens) */
  std::u32string chars = PlainChars(text);
  if (lang.empty() && !times.empty() && chars.size() == times.size()) {
    ch.partial_origin = origin;
    ch.partial_chars = std::move(chars);
    ch.partial_times = std::move(times);
  } else {
    ch.partial_origin = -1;
  }
  ch.partial_cost = wall;
  const double audio_sec = static_cast<double>(n) / kSampleRate;
  /* another language's partial: its post-processing set (docs/MULTILINGUAL.md) */
  const std::string eff_lang = lang.empty() ? impl_->opt.language : lang;
  const std::string shown = eff_lang != "ja" ? PostprocessLang(text, eff_lang)
                            : impl_->opt.numerals_digits ? ConvertNumerals(text) : text;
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
  ev.channel = ch.index < 0 ? 0 : ch.index;
  ev.language = eff_lang.c_str();
  if (ch.index >= 0) ev.spk_id = ch.speaker.c_str();
  StampUnix(&ev, time_offset_);
  Emit(ev);
}

const float* RepairSamples(const float* samples, int32_t n, std::vector<float>* copy, std::atomic<int64_t>* repaired) {
  bool bad = false;
  for (int32_t i = 0; i < n && !bad; ++i) bad = !(samples[i] >= -1.0f && samples[i] <= 1.0f); /* also true for NaN */
  if (!bad) return samples;
  copy->assign(samples, samples + n);
  for (float& v : *copy) v = std::isfinite(v) ? std::max(-1.0f, std::min(1.0f, v)) : 0.0f;
  ++*repaired;
  return copy->data();
}

void Engine::FinalizeSpan(ChannelState& ch, int64_t core_start, int64_t core_end, int64_t pad_start,
                          int64_t pad_end, const std::vector<float>* fallback, bool cut_end, const char* why, bool faint) {
  const double sr = kSampleRate;
  RescueGap(ch, pad_start, false);
  if (Auditing()) {
    /* audio between the last job and this one that has sound: in no final */
    const int64_t g0 = std::max(ch.covered, ch.ring.Start()), g1 = std::min(pad_start, ch.ring.End());
    if (g1 - g0 >= static_cast<int64_t>(0.05 * sr)) {
      const std::vector<float> gap = ch.ring.Slice(g0, g1);
      const int32_t fr = static_cast<int32_t>(0.02 * sr);
      double peak = 0.0;
      int32_t loud = 0;
      for (size_t i = 0; i + fr <= gap.size(); i += fr) {
        double e = 0.0;
        for (int32_t k = 0; k < fr; ++k) e += static_cast<double>(gap[i + k]) * gap[i + k];
        const double rms = std::sqrt(e / fr);
        peak = std::max(peak, rms);
        loud += rms >= 0.01; /* -40 dBFS */
      }
      Audit("gap", "\"ch\":" + std::to_string(ch.index) + ",\"t0\":" + FormatFixed(g0 / sr, 3) + ",\"t1\":" +
                       FormatFixed(g1 / sr, 3) + ",\"peak_db\":" + FormatFixed(20.0 * std::log10(peak + 1e-9), 1) +
                       ",\"loud_sec\":" + FormatFixed(loud * 0.02, 2));
    }
    Audit("job", "\"ch\":" + std::to_string(ch.index) + ",\"why\":\"" + why + "\",\"core\":[" +
                     FormatFixed(core_start / sr, 3) + "," + FormatFixed(core_end / sr, 3) + "],\"audio\":[" +
                     FormatFixed(pad_start / sr, 3) + "," + FormatFixed(pad_end / sr, 3) + "],\"cut_end\":" +
                     (cut_end ? "1" : "0"));
  }
  ch.covered = std::max(ch.covered, pad_end);
  /* the piece after an early / sentence commit: it starts at the cut, in
   * speech, with no pre-roll (turn commits give the pause as pre-roll) */
  const bool cut_start = pad_start == core_start && core_start > 0 && core_start == ch.committed;
  std::vector<float> audio = ch.ring.Slice(pad_start, pad_end);
  double lost_head = 0.0;
  if ((ch.ring.Start() > core_start || audio.empty()) && fallback) {
    audio = *fallback;
    pad_start = core_start;
    core_end = core_start + static_cast<int64_t>(audio.size());
  } else {
    if (ch.ring.Start() > core_start) {
      /* not a short utterance: speech the ring no longer holds. Counted,
       * audited and carried on the final (lost_head_sec) so a trimmed final
       * is told apart from a short one. */
      const int64_t lost = std::min(ch.ring.Start(), core_end) - core_start;
      lost_head = lost / sr;
      stats_span_head_lost_ += lost;
      if (Auditing())
        Audit("trimmed", "\"ch\":" + std::to_string(ch.index) + ",\"why\":\"" + why + "\",\"lost_sec\":" +
                             FormatFixed(lost / sr, 3) + ",\"t0\":" + FormatFixed(core_start / sr, 3));
    }
    pad_start = std::max(pad_start, ch.ring.Start());
  }
  const double speech_t1 = std::min(core_end, pad_start + static_cast<int64_t>(audio.size())) / sr;
  /* asr_speaker_split_sec: the voice before the final, for its speaker changes */
  std::shared_ptr<const std::vector<float>> before;
  if (impl_->opt.asr_speaker_split_sec > 0.0 && diarizer_ && diarizer_->SegmentationLoaded()) {
    const int64_t b0 = std::max(ch.ring.Start(), pad_start + static_cast<int64_t>(audio.size()) - static_cast<int64_t>(10 * sr));
    if (b0 < pad_start) before = std::make_shared<const std::vector<float>>(ch.ring.Slice(b0, pad_start));
  }
  if (ch.index >= 0 && impl_->opt.channel_min_share > 0.0) {
    /* input_mode=separate, the backup of the gate: an utterance with little
     * of the channel's own speaker is someone else's voice leaking in */
    const int64_t f0 = core_start / ChannelGate::kFrame;
    const int64_t f1 = std::max(f0 + 1, core_end / ChannelGate::kFrame);
    const double share = ch.gate.Share(f0, f1);
    if (share < impl_->opt.channel_min_share) {
      if (Auditing()) {
        Audit("drop", "\"why\":\"channel_share\",\"ch\":" + std::to_string(ch.index) + ",\"t0\":" +
                          FormatFixed(core_start / sr, 3) + ",\"t1\":" + FormatFixed(core_end / sr, 3) +
                          ",\"share\":" + FormatFixed(share, 3));
      }
      return;
    }
  }
  if (!async_) {
    auto lock = WorkLock();
    job_.offset = time_offset_;
    job_.channel = ch.index;
    job_.lost_head_sec = lost_head;
    job_.faint = faint;
    FinalizeAudio(audio, pad_start / sr, core_start / sr, speech_t1, cut_end, nullptr, cut_start, before.get());
    return;
  }
  if (audio.empty()) return;
  FinalJob job;
  job.audio = std::make_shared<const std::vector<float>>(std::move(audio));
  job.audio_t0 = pad_start / sr;
  job.speech_t0 = core_start / sr;
  job.speech_t1 = speech_t1;
  job.lost_head_sec = lost_head;
  job.faint = faint;
  job.cut_end = cut_end;
  job.cut_start = cut_start;
  job.before = std::move(before);
  job.time_offset = time_offset_;
  job.channel = ch.index;
  /* asr_unit=piece with diarization decodes per speaker piece: no whole decode */
  queue_.Submit(std::move(job), impl_->opt.segment_decode || !diarizer_);
}

/* Voice the VAD did not take in [g0, g1): the same model asked again at a
 * lower threshold. Under music or loud noise the first pass (its threshold is
 * set for clean segment edges) leaves whole utterances out that the
 * recognizer can read. Only called on gaps with sound, so ordinary input does
 * not pay for it. *talking: the last one has not ended at g1. */
std::vector<std::pair<int64_t, int64_t>> Engine::FaintVoice([[maybe_unused]] ChannelState& ch,
                                                            [[maybe_unused]] int64_t g0, [[maybe_unused]] int64_t g1,
                                                            [[maybe_unused]] bool* talking) {
  std::vector<std::pair<int64_t, int64_t>> out;
#if SHERPA_EMBED_ASR_HAS_SHERPA
  if (!impl_->faint_vad) { /* on first use: most sessions never need it */
    SherpaOnnxVadModelConfig c = impl_->vad_config;
    c.silero_vad.threshold = static_cast<float>(impl_->opt.vad_rescue_threshold);
    impl_->faint_vad = SherpaOnnxCreateVoiceActivityDetector(&c, impl_->vad_buffer_sec);
    if (!impl_->faint_vad) return out;
  }
  const SherpaOnnxVoiceActivityDetector* vad = impl_->faint_vad;
  SherpaOnnxVoiceActivityDetectorReset(vad);
  /* a second of what came before: the model starts without a state */
  const int64_t from = std::max(ch.ring.Start(), g0 - kSampleRate);
  const std::vector<float> x = ch.ring.Slice(from, g1);
  /* window by window: the detector decides once per call */
  for (size_t i = 0; i + static_cast<size_t>(kVadWindow) <= x.size(); i += static_cast<size_t>(kVadWindow))
    SherpaOnnxVoiceActivityDetectorAcceptWaveform(vad, x.data() + i, kVadWindow);
  *talking = SherpaOnnxVoiceActivityDetectorDetected(vad) != 0;
  SherpaOnnxVoiceActivityDetectorFlush(vad);
  while (!SherpaOnnxVoiceActivityDetectorEmpty(vad)) {
    const SherpaOnnxSpeechSegment* seg = SherpaOnnxVoiceActivityDetectorFront(vad);
    const int64_t a = std::max(g0, from + seg->start), b = std::min(g1, from + seg->start + seg->n);
    SherpaOnnxDestroySpeechSegment(seg);
    SherpaOnnxVoiceActivityDetectorPop(vad);
    if (b > a) out.emplace_back(a, b);
  }
#endif
  return out;
}

void Engine::RescueGap(ChannelState& ch, int64_t upto, bool open) {
  const double db = impl_->opt.vad_rescue_db;
  /* one microphone per speaker: the gate decides, others' voices leak in */
  if (db >= 0.0 || ch.rescuing || ch.index >= 0) return;
  const double sr = kSampleRate;
  const int64_t g0 = std::max(ch.covered, ch.ring.Start()), g1 = std::min(upto, ch.ring.End());
  const int64_t min_len = static_cast<int64_t>(std::max(0.1, impl_->opt.vad_rescue_sec) * sr);
  if (g1 - g0 < min_len) return;
  const std::vector<float> gap = ch.ring.Slice(g0, g1);
  const int32_t fr = static_cast<int32_t>(0.02 * sr);
  auto frame_rms = [fr](const std::vector<float>& x) {
    std::vector<double> r;
    r.reserve(x.size() / static_cast<size_t>(fr));
    for (size_t i = 0; i + static_cast<size_t>(fr) <= x.size(); i += static_cast<size_t>(fr)) {
      double e = 0.0;
      for (int32_t k = 0; k < fr; ++k) e += static_cast<double>(x[i + k]) * x[i + k];
      r.push_back(std::sqrt(e / fr));
    }
    return r;
  };
  /* loud enough in itself and against the room: the noise floor is the 20th
   * percentile of 20 ms frames over the last 10 s (a noisy room is not speech) */
  double floor = 0.0;
  {
    const int64_t h0 = std::max(ch.ring.Start(), g1 - static_cast<int64_t>(10.0 * sr));
    std::vector<double> fr_rms = frame_rms(ch.ring.Slice(h0, g1));
    if (!fr_rms.empty()) {
      std::nth_element(fr_rms.begin(), fr_rms.begin() + static_cast<std::ptrdiff_t>(fr_rms.size() / 5), fr_rms.end());
      floor = fr_rms[fr_rms.size() / 5];
    }
  }
  const double sound = std::pow(10.0, db / 20.0);
  const double thr = std::max(sound, floor * std::pow(10.0, impl_->opt.vad_rescue_snr_db / 20.0));
  const std::vector<double> rms = frame_rms(gap);
  const int32_t nf = static_cast<int32_t>(rms.size());
  const int32_t bridge = 10; /* 0.2 s of quiet inside a run */
  struct Run {
    int64_t first, second;
    int64_t loud; /* samples of it well over the floor: heard without the second look */
    bool operator<(const Run& o) const { return first < o.first; }
  };
  std::vector<Run> runs;
  for (int32_t f = 0; f < nf;) {
    if (rms[static_cast<size_t>(f)] < thr) { ++f; continue; }
    int32_t a = f, b = f + 1, quiet = 0;
    for (int32_t g = f + 1; g < nf; ++g) {
      if (rms[static_cast<size_t>(g)] >= thr) { b = g + 1; quiet = 0; }
      else if (++quiet > bridge) break;
    }
    f = b + 1;
    const int64_t ca = g0 + static_cast<int64_t>(a) * fr, cb = g0 + static_cast<int64_t>(b) * fr;
    if (cb - ca >= min_len) runs.push_back({ca, cb, cb - ca});
  }
  bool talking = false;
  const int64_t loud = std::count_if(rms.begin(), rms.end(), [&](double r) { return r >= sound; });
  if (impl_->opt.vad_rescue_threshold > 0.0 && loud * fr >= std::max<int64_t>(min_len, (g1 - g0) / 4)) {
    const std::vector<Run> heard = runs;
    for (const auto& v : FaintVoice(ch, g0, g1, &talking))
      if (v.second - v.first >= std::max(min_len, static_cast<int64_t>(kFaintMinSec * sr)))
        runs.push_back({v.first, v.second, 0});
    std::sort(runs.begin(), runs.end());
    size_t k = 0; /* overlapping ones: one span */
    for (size_t i = 1; i < runs.size(); ++i) {
      if (runs[i].first <= runs[k].second) {
        runs[k].second = std::max(runs[k].second, runs[i].second);
        runs[k].loud += runs[i].loud;
      } else {
        runs[++k] = runs[i];
      }
    }
    if (!runs.empty()) runs.erase(runs.begin() + static_cast<std::ptrdiff_t>(k) + 1, runs.end());
    /* mostly loud: taken as it was without the second look. Its faint surroundings would
     * make the decode longer without the check for clear text (room noise -> a greeting). */
    std::vector<Run> kept;
    for (const Run& r : runs) {
      if (r.loud * 2 < r.second - r.first) {
        kept.push_back(r);
        continue;
      }
      for (const Run& h : heard)
        if (h.first >= r.first && h.second <= r.second) kept.push_back(h);
    }
    runs.swap(kept);
  }
  int64_t next = g1; /* open: where the next look starts */
  bool cut = false;
  if (open) {
    next = g1 - static_cast<int64_t>(0.5 * sr); /* a start the VAD is not sure of yet */
    if (!runs.empty() && (talking || runs.back().second > next)) {
      auto& last = runs.back(); /* may still go on: left for the next look ... */
      if (g1 - last.first < static_cast<int64_t>(kFaintPieceSec * sr)) {
        next = std::min(next, std::max(g0, last.first - static_cast<int64_t>(0.2 * sr)));
        runs.pop_back();
      } else {
        /* ... but music can hold it open for good: a piece now, cut where the
         * last seconds are quietest (0.2 s) */
        const int32_t w = 10, hi = nf - 25, lo = std::max(0, nf - 150);
        double best = 1e30;
        int32_t at = hi;
        for (int32_t f = lo; f + w <= hi; ++f) {
          double e = 0.0;
          for (int32_t k = 0; k < w; ++k) e += rms[static_cast<size_t>(f + k)] * rms[static_cast<size_t>(f + k)];
          if (e < best) { best = e; at = f + w / 2; }
        }
        next = g0 + static_cast<int64_t>(at) * fr;
        last.second = next;
        cut = true;
      }
    }
  }
  const int64_t pad = static_cast<int64_t>(0.2 * sr);
  struct Rescuing { /* off again also when the decode throws */
    bool& on;
    explicit Rescuing(bool& flag) : on(flag) { on = true; }
    ~Rescuing() { on = false; }
  } rescuing(ch.rescuing);
  for (size_t i = 0; i < runs.size(); ++i) {
    const int64_t from = runs[i].first, to = runs[i].second;
    const bool faint = runs[i].loud * 2 < to - from;
    const bool last_cut = cut && i + 1 == runs.size();
    FinalizeSpan(ch, from, to, std::max(std::max(g0, ch.covered), from - pad),
                 last_cut ? to : std::min(open ? next : g1, to + pad), nullptr, last_cut,
                 faint ? "faint" : "rescue", faint);
  }
  if (open) {
    ch.covered = std::max(ch.covered, next);
    if (!runs.empty()) ch.committed = std::max(ch.committed, next); /* no later final reads it again */
  }
}

void Engine::MaybeEarlyCommit(ChannelState& ch, int64_t end) {
  const double limit = impl_->opt.early_commit_sec;
  if (limit <= 0) return;
  const double sr = kSampleRate;
  const int64_t start = std::max(ch.buffer_start, ch.committed);
  if (end - start < static_cast<int64_t>(limit * sr)) return;
  if (end - ch.last_commit_try < static_cast<int64_t>(0.25 * sr)) return;
  ch.last_commit_try = end;
  const int64_t guard = static_cast<int64_t>(impl_->opt.early_commit_guard_sec * sr);
  const int64_t lo = start + static_cast<int64_t>(2.0 * sr);
  const int64_t hi = end - guard;
  if (hi - lo < static_cast<int64_t>(0.2 * sr)) return;
  /* positions below are offsets from lo: a clipped slice would cut elsewhere */
  if (!ch.ring.Holds(lo, hi)) return;
  const std::vector<float> audio = ch.ring.Slice(lo, hi);
  const int32_t frame = static_cast<int32_t>(0.02 * sr);
  const QuietFrame q = FindQuietFrame(audio, frame, impl_->opt.early_commit_quiet_db, impl_->opt.early_commit_quiet_rel);
  if (q.frame < 0) return;
  const int32_t kmin = q.frame;
  const bool quiet = q.quiet;
  const double factor = impl_->opt.early_commit_force_factor;
  const bool forced = factor > 0 && end - start >= static_cast<int64_t>(factor * limit * sr);
  if (!quiet && !forced) return;
  const int64_t cut = lo + static_cast<int64_t>(kmin) * frame + frame / 2;
  FinalizeSpan(ch, start, cut, TakePreroll(ch, start), cut, nullptr, true, "early");
  ch.committed = cut;
  ch.buffer_start = cut;
  ch.partial_t0 = cut / sr;
}

int64_t Engine::TakePreroll(ChannelState& ch, int64_t start) {
  const int64_t p = ch.preroll_from;
  ch.preroll_from = -1;
  return (p >= 0 && p <= start && start == ch.committed) ? p : start;
}

void Engine::MaybeTurnCommit(ChannelState& ch, int64_t end) {
  if (!impl_->opt.turn_commit || !diarizer_ || !diarizer_->EmbeddingLoaded() ||
      (ch.index >= 0 && (ch.fixed_speaker || !SpeakersByVoice()))) return;
  const double sr = kSampleRate;
  const int64_t start = std::max(ch.buffer_start, ch.committed);
  const int64_t win = static_cast<int64_t>(impl_->opt.turn_commit_window_sec * sr);
  const int64_t guard = static_cast<int64_t>(impl_->opt.turn_commit_guard_sec * sr);
  if (end - start < 2 * win + guard) return;
  const double turn_iv = impl_->opt.turn_commit_interval_sec > 0
                             ? impl_->opt.turn_commit_interval_sec
                             : 0.25;
  if (end - ch.last_turn_try < static_cast<int64_t>(turn_iv * sr)) return;
  ch.last_turn_try = end;
  if (!ch.ring.Holds(start, end)) return; /* offsets from start: no clipped slice */
  const std::vector<float> audio = ch.ring.Slice(start, end);
  const int32_t n = static_cast<int32_t>(audio.size());
  int32_t checked = 0, p_lo = -1, p_hi = -1;
  const int64_t after = ch.turn_checked - start;
  const int32_t cut = diarizer_->FindTurnCut(
      audio.data(), n, static_cast<int32_t>(win), static_cast<int32_t>(n - win - guard),
      static_cast<int32_t>(win), impl_->opt.turn_commit_threshold, impl_->opt.turn_commit_pause_sec,
      static_cast<int32_t>(std::max<int64_t>(after, std::numeric_limits<int32_t>::min())), EmbedCache::At(ch.index, start),
      &checked, &p_lo, &p_hi);
  ch.turn_checked = start + checked;
  if (cut < 0) return;
  const int64_t abs_cut = start + cut;
  /* Head pads into the pause; the rest gets the pause as pre-roll. */
  FinalizeSpan(ch, start, abs_cut, TakePreroll(ch, start), std::max(abs_cut, start + p_hi), nullptr, true, "turn");
  ch.preroll_from = std::min(abs_cut, start + p_lo);
  ch.committed = abs_cut;
  ch.buffer_start = abs_cut;
  ch.partial_t0 = abs_cut / sr;
  ch.partial_origin = -1;
}

void Engine::MaybeSentenceCommit(ChannelState& ch, int64_t end) {
  if (!impl_->opt.sentence_commit || !impl_->punct.Loaded() || impl_->opt.punctuation != 2) return;
  if (ch.partial_origin < 0 || ch.partial_origin != ch.buffer_start) return;
  const double sr = kSampleRate;
  const int64_t start = std::max(ch.buffer_start, ch.committed);
  if (end - start < static_cast<int64_t>(impl_->opt.sentence_commit_min_sec * sr)) return;
  const int64_t guard = static_cast<int64_t>(impl_->opt.sentence_commit_guard_sec * sr);
  SentenceGapParams gp;
  gp.gap_sec = impl_->opt.sentence_commit_gap_sec;
  gp.min_logodds = impl_->opt.sentence_commit_logodds;
  gp.min_evidence = impl_->opt.sentence_commit_min_evidence;
  int64_t best_lo = -1, best_hi = -1;
  if (!FindSentenceGap(ch.partial_chars, ch.partial_times, ch.partial_origin, start, end - guard, sr, gp,
                       [&](const std::u32string& text, int32_t* evidence) {
                         return impl_->punct.EndProb(text, evidence);
                       },
                       &best_lo, &best_hi))
    return;
  if (!ch.ring.Holds(best_lo, best_hi)) return; /* the frame index below is an offset from best_lo */
  const std::vector<float> seg = ch.ring.Slice(best_lo, best_hi);
  const int32_t frame = static_cast<int32_t>(0.02 * sr);
  const int32_t kmin = LowestEnergyFrame(seg, frame);
  const int64_t cut = kmin < 0 ? (best_lo + best_hi) / 2 : best_lo + static_cast<int64_t>(kmin) * frame + frame / 2;
  FinalizeSpan(ch, start, cut, TakePreroll(ch, start), cut, nullptr, false, "sentence");
  ch.committed = cut;
  ch.buffer_start = cut;
  ch.partial_t0 = cut / sr;
  ch.partial_origin = -1;
}

bool Engine::PushPcm(const float* samples, int32_t num_samples) {
  if (impl_ && impl_->resample_filter && samples && num_samples > 0) return PushResampled(&samples, 1, num_samples);
  return PushPcm16k(samples, num_samples);
}

bool Engine::PushPcm16k(const float* samples, int32_t num_samples) {
  if (!impl_ || !samples || num_samples <= 0) {
    SetLastError("PushPcm: invalid state or empty input", ASR_ERR_INVALID_ARGUMENT);
    return false;
  }
#if !SHERPA_EMBED_ASR_HAS_SHERPA
  SetLastError("Built without sherpa-onnx", ASR_ERR_UNSUPPORTED);
  return false;
#else
  if (!impl_->Ch(0).vad || !impl_->asr) {
    SetLastError("Engine not initialized", ASR_ERR_NOT_READY);
    return false;
  }
  if (async_ && WorkerFailed()) return false; /* python: raised from submit() */
  if (impl_->separate) {
    SetLastError("PushPcm: the stream has several channels (push_pcm_channels); reset or flush first", ASR_ERR_BUSY);
    return false;
  }
  if (!stream_open_) OpenStream(num_samples);
  if (impl_->opt.session_audio) impl_->session_audio.Append(samples, num_samples);
  return PushChannel(impl_->Ch(0), samples, num_samples);
#endif
}

#if SHERPA_EMBED_ASR_HAS_SHERPA
/* One VAD window (ch.vad_fed is its start). input_mode=separate mutes a
 * channel while someone else speaks (GateFrames): only the gate's dither is
 * left. After kSettle such windows without speech the VAD is not run on
 * them; when the gate opens again it first gets the last kLead of them. Its
 * segment starts reach back only two windows and the minimum speech, but its
 * state depends on more: after 0.3 s or 1 s of them the leftovers of the other
 * speaker gave more short finals than without the skip, after 3 s not. The
 * windows never fed are added to the segment starts (ch.vad_skipped). */
void Engine::FeedVad(ChannelState& ch, const float* win) {
  constexpr int32_t kSettle = 32;                                 /* 1 s */
  constexpr size_t kLead = 96 * static_cast<size_t>(kVadWindow); /* 3 s */
  const bool muted = ch.index >= 0 && ch.gate.Muted(ch.vad_fed, ch.vad_fed + kVadWindow);
  ch.vad_muted = muted ? std::min(ch.vad_muted + 1, kSettle + 1) : 0;
  if (ch.vad_muted > kSettle && !ch.speech_started && SherpaOnnxVoiceActivityDetectorDetected(ch.vad) == 0 &&
      SherpaOnnxVoiceActivityDetectorEmpty(ch.vad)) {
    ch.vad_held.insert(ch.vad_held.end(), win, win + kVadWindow);
    if (ch.vad_held.size() >= 2 * kLead) { /* dropped in blocks, not one move per window */
      const size_t drop = ch.vad_held.size() - kLead;
      ch.vad_held.erase(ch.vad_held.begin(), ch.vad_held.begin() + static_cast<std::ptrdiff_t>(drop));
      ch.vad_skipped += static_cast<int64_t>(drop);
      stats_vad_skipped_ += static_cast<int64_t>(drop);
    }
    return;
  }
  if (!ch.vad_held.empty()) {
    SherpaOnnxVoiceActivityDetectorAcceptWaveform(ch.vad, ch.vad_held.data(), static_cast<int32_t>(ch.vad_held.size()));
    ch.vad_held.clear();
  }
  SherpaOnnxVoiceActivityDetectorAcceptWaveform(ch.vad, win, kVadWindow);
}
#endif

/* One input channel: its conditioner, ring, VAD and commit policies
 * (docs/MULTICHANNEL_PLAN.md stage 1; a single microphone is channel 0). */
bool Engine::PushChannel(ChannelState& ch, const float* samples, int32_t num_samples) {
#if !SHERPA_EMBED_ASR_HAS_SHERPA
  (void)ch;
  (void)samples;
  (void)num_samples;
  return false;
#else
  /* Feed a large push in pieces of at most 1 s, as a live host does. The
   * ring trims to Capacity() once it holds 2 * Capacity(), so with a piece
   * P <= Capacity() / 2 every sample the VAD has yet to read is held, and
   * while the VAD reads a piece at least Capacity() - P samples of history
   * before it are held too. Capacity() is longest utterance + 2 * pad + 2 s
   * (Engine::Create), so a 1 s piece keeps every span a final, partial or
   * early commit can ask for -- the same as 1 s live pushes. One push the
   * size of the ring used to drop the history and the unread audio alike. */
  const int64_t piece =
      std::max<int64_t>(kVadWindow, std::min<int64_t>(static_cast<int64_t>(kSampleRate), ch.ring.Capacity() / 2));
  if (num_samples > piece) {
    for (int64_t at = 0; at < num_samples; at += piece) {
      const int32_t k = static_cast<int32_t>(std::min<int64_t>(piece, num_samples - at));
      if (!PushChannel(ch, samples + at, k)) return false;
    }
    return true;
  }
  const double sr = kSampleRate;
  /* The host's samples are float [-1, 1]. A NaN / Inf (a glitching driver,
   * an uninitialised buffer) reached the fbank and failed the final ("mel
   * energy is nan"), and the session with it; far out-of-range values made
   * the VAD hear nothing. Scan; only a bad chunk is copied and repaired:
   * non-finite -> 0, beyond +-1 -> +-1. */
  samples = RepairSamples(samples, num_samples, &ch.sanitized, &stats_input_repaired_);
  if (ch.conditioner.Enabled() && ch.vad_split) {
    /* ASR and diarization: high-pass only; the VAD: + gain (+ its high-pass) */
    ch.conditioned.resize(static_cast<size_t>(num_samples));
    ch.vad_feed.resize(static_cast<size_t>(num_samples));
    ch.conditioner.ProcessSplit(samples, ch.conditioned.data(), ch.vad_feed.data(),
                                    static_cast<size_t>(num_samples));
    samples = ch.conditioned.data();
    ch.vad_pending.insert(ch.vad_pending.end(), ch.vad_feed.begin(), ch.vad_feed.end());
    std::lock_guard<std::mutex> lock(impl_->audio_stats_mu);
    ch.audio_stats = ch.conditioner.Stats();
  } else if (ch.conditioner.Enabled()) {
    /* high-pass + gain for clearly quiet speech, in place on a copy (the
     * caller's buffer is const): VAD, ASR and diarization all hear it */
    ch.conditioned.assign(samples, samples + num_samples);
    ch.conditioner.Process(ch.conditioned.data(), ch.conditioned.size());
    samples = ch.conditioned.data();
    std::lock_guard<std::mutex> lock(impl_->audio_stats_mu);
    ch.audio_stats = ch.conditioner.Stats();
  }
  ch.ring.Append(samples, num_samples);
  const int64_t end = ch.ring.End();
  size_t vad_used = 0; /* split mode: consumed from vad_pending */
  while (ch.vad_fed + kVadWindow <= end) {
    if (ch.vad_split && ch.conditioner.Enabled()) {
      FeedVad(ch, ch.vad_pending.data() + vad_used);
      vad_used += kVadWindow;
    } else {
      size_t got = 0;
      const float* win = ch.ring.View(ch.vad_fed, ch.vad_fed + kVadWindow, &got);
      if (got == static_cast<size_t>(kVadWindow)) {
        FeedVad(ch, win);
      } else {
        /* not all held (cannot happen while the ring keeps seconds): the VAD
         * always reads a whole window */
        ++stats_vad_zero_padded_; /* audited: stats_json vad_zero_padded */
        std::vector<float> pad(static_cast<size_t>(kVadWindow), 0.f);
        if (got) std::copy(win, win + got, pad.begin());
        FeedVad(ch, pad.data());
      }
    }
    const bool detected = SherpaOnnxVoiceActivityDetectorDetected(ch.vad) != 0;
    if (!ch.speech_started && detected) {
      ch.speech_started = true;
      ch.partial_t0 = ch.vad_fed / sr;
      ch.partial_clock = std::chrono::steady_clock::time_point{};
    }
    ch.vad_fed += kVadWindow;
    LimitVadSegment(ch, detected);
  }
  if (vad_used) ch.vad_pending.erase(ch.vad_pending.begin(), ch.vad_pending.begin() + static_cast<std::ptrdiff_t>(vad_used));
  if (!ch.speech_started) {
    const int64_t keep = std::max<int64_t>(10 * kVadWindow,
                                           static_cast<int64_t>((impl_->opt.speech_pad_sec + 0.5) * sr));
    ch.buffer_start = std::max(ch.buffer_start, end - keep);
    /* long without a segment: look now, not when the next one comes (the
     * ring forgets, and a live host waits for the text) */
    if (impl_->opt.vad_rescue_threshold > 0.0 && end - ch.covered >= static_cast<int64_t>(kFaintScanSec * sr))
      RescueGap(ch, end, true);
  } else {
    MaybeEarlyCommit(ch, end);
    MaybeTurnCommit(ch, end);
  }
  if (ch.speech_started && impl_->opt.emit_partials) {
    const auto now = std::chrono::steady_clock::now();
    const double interval = impl_->opt.partial_interval_sec;
    const double duty = impl_->opt.partial_max_duty;
    const double wait = (duty > 0.0 && duty < 1.0)
                            ? std::max(interval, ch.partial_cost * (1.0 / duty - 1.0))
                            : interval;
    bool due = impl_->opt.partial_stream_clock
                   ? end - ch.last_partial_sample >= static_cast<int64_t>(interval * sr)
                   : std::chrono::duration<double>(now - ch.partial_clock).count() > wait;
    const double growth = impl_->opt.partial_growth;
    if (due && growth > 0.0 && ch.last_partial_start == ch.buffer_start)
      /* same open utterance: wait for geometric growth (python partial_growth) */
      due = static_cast<double>(end - ch.buffer_start) >= (1.0 + growth) * ch.last_partial_len;
    /* python submit_partial: partials are disposable, skipped while finals wait */
    if (due && async_ && PendingSeconds() > 0.0) due = false;
    if (due) {
      size_t n = 0;
      const float* pcm = ch.ring.View(ch.buffer_start, end, &n); /* no copy: decoded before the next push */
      /* the char times are offsets from where the audio starts: when the ring
       * no longer holds the buffer start, that is the ring's start */
      DecodePartial(ch, pcm, n, ch.partial_t0, end / sr, std::max(ch.buffer_start, ch.ring.Start()));
      ch.partial_clock = std::chrono::steady_clock::now(); /* after the decode */
      ch.last_partial_sample = end;
      ch.last_partial_start = ch.buffer_start;
      ch.last_partial_len = static_cast<double>(end - ch.buffer_start);
    }
    MaybeSentenceCommit(ch, end);
  }
  const int64_t pad = static_cast<int64_t>(impl_->opt.speech_pad_sec * sr);
  while (!SherpaOnnxVoiceActivityDetectorEmpty(ch.vad)) {
    const SherpaOnnxSpeechSegment* seg = SherpaOnnxVoiceActivityDetectorFront(ch.vad);
    std::vector<float> raw(seg->samples, seg->samples + seg->n);
    int64_t core_start = seg->start + ch.vad_skipped;
    const int64_t core_end = core_start + seg->n;
    SherpaOnnxDestroySpeechSegment(seg);
    SherpaOnnxVoiceActivityDetectorPop(ch.vad);
    auto& cuts = ch.vad_cut_ends;
    const auto hit = std::find(cuts.begin(), cuts.end(), core_end);
    const bool forced = hit != cuts.end();
    if (Auditing()) {
      Audit("vad", "\"ch\":" + std::to_string(ch.index) + ",\"t0\":" + FormatFixed(core_start / sr, 3) +
                       ",\"t1\":" + FormatFixed(core_end / sr, 3) + ",\"forced\":" + (forced ? "1" : "0"));
    }
    if (forced) {
      cuts.erase(hit);
      if (ContinuesAcrossVadCut()) {
        /* Not an utterance end: early commits keep finalizing it. */
        if (ch.continue_from < 0) ch.continue_from = core_start;
        continue;
      }
    }
    const std::vector<float>* fallback = &raw;
    if (ch.continue_from >= 0) {
      /* Closes an utterance that began before a forced VAD cut (in the ring). */
      core_start = ch.continue_from;
      fallback = nullptr;
      ch.continue_from = -1;
    }
    int64_t pad_start = std::max<int64_t>(0, core_start - pad);
    int64_t pad_end = core_end + pad;
    if (core_start == ch.vad_hard_cut) {
      pad_start = core_start; /* the other side of a hard cut: no overlap */
      ch.vad_hard_cut = -1;
    }
    if (forced) {
      pad_end = core_end; /* hard cut (no early commit): no overlap either */
      ch.vad_hard_cut = core_end;
    }
    if (ch.committed > core_start) {
      const int64_t skip = std::min<int64_t>(static_cast<int64_t>(raw.size()), ch.committed - core_start);
      raw.erase(raw.begin(), raw.begin() + static_cast<std::ptrdiff_t>(skip));
      core_start = ch.committed;
      pad_start = TakePreroll(ch, core_start);
    }
    ch.preroll_from = -1;
    if (core_end > core_start) FinalizeSpan(ch, core_start, core_end, pad_start, pad_end, fallback);
    /* The VAD closes a segment only after its trailing silence, by when the
     * pushed chunk may already hold the next speech (vad_seg_from: where the
     * VAD detects speech again). The next utterance starts there (with its
     * pad, after this one's audio), not at the end of the chunk: the speech
     * between would be in no final once an early commit takes the buffer
     * start as its start. */
    const int64_t again = ch.vad_seg_from;
    if (again >= core_end && again < ch.ring.End()) {
      ch.buffer_start = std::max(std::max(pad_end, core_end), again - pad);
      ch.speech_started = true;
      ch.partial_t0 = ch.buffer_start / static_cast<double>(kSampleRate);
      ch.partial_clock = std::chrono::steady_clock::time_point{};
    } else {
      ch.buffer_start = ch.ring.End();
      ch.speech_started = false;
    }
  }
  int64_t cut = -1;
  if (ch.vad_cut_ended >= 0 && ch.vad_cut_ends.empty()) {
    cut = ch.vad_cut_ended;
    ch.vad_cut_ended = -1;
  }
  if (cut >= 0 && ch.continue_from >= 0) {
    /* Speech stopped right at a forced cut: close the open utterance. */
    int64_t start = ch.continue_from;
    ch.continue_from = -1;
    int64_t pad_start = std::max<int64_t>(0, start - pad);
    if (ch.committed > start) {
      start = ch.committed;
      pad_start = TakePreroll(ch, start);
    }
    ch.preroll_from = -1;
    if (cut > start) FinalizeSpan(ch, start, cut, pad_start, cut + pad, nullptr, false, "vad_cut");
    ch.buffer_start = ch.ring.End();
    ch.speech_started = false;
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
void Engine::LimitVadSegment([[maybe_unused]] ChannelState& ch, bool detected) {
#if SHERPA_EMBED_ASR_HAS_SHERPA
  if (ch.vad_cut_watch) {
    ch.vad_cut_watch = false;
    if (!detected) ch.vad_cut_ended = ch.vad_last_cut;
  }
  if (!detected) {
    ch.vad_seg_from = -1;
    return;
  }
  if (ch.vad_seg_from < 0) {
    ch.vad_seg_from = ch.vad_fed - kVadWindow;
    return;
  }
  const int64_t limit = static_cast<int64_t>(static_cast<double>(impl_->config.max_speech_sec) * kSampleRate);
  if (limit > 0 && ch.vad_fed - ch.vad_seg_from >= limit) {
    SherpaOnnxVoiceActivityDetectorFlush(ch.vad);
    ch.vad_cut_ends.push_back(ch.vad_fed); /* a forced segment ends at the fed edge */
    ch.vad_last_cut = ch.vad_fed;
    ch.vad_cut_watch = true;
    ch.vad_seg_from = -1;
  }
#else
  (void)detected;
#endif
}

void Engine::FlushChannel(ChannelState& ch, double sr) {
#if SHERPA_EMBED_ASR_HAS_SHERPA
  if (ch.index >= 0 && !ch.gate.pending.empty()) {
    /* the last < 10 ms of a channel: through with the gate's current gain */
    std::vector<float> tail = ch.gate.pending;
    for (float& v : tail) v *= ch.gate.gain;
    ch.gate.pending.clear();
    PushChannel(ch, tail.data(), static_cast<int32_t>(tail.size()));
  }
#endif
  const int64_t end = ch.ring.End();
  if (!ch.speech_started) RescueGap(ch, end, false); /* sound after the last job, never taken by the VAD */
  if (ch.speech_started && end > ch.buffer_start) {
    const int64_t pad = static_cast<int64_t>(impl_->opt.speech_pad_sec * sr);
    const int64_t start = ch.buffer_start;
    const int64_t pad_start = ch.committed >= start ? start : std::max<int64_t>(0, start - pad);
    FinalizeSpan(ch, start, end, std::max(pad_start, ch.committed), end, nullptr, false, "flush");
  }
}

bool Engine::Flush() {
  if (!impl_) return false;
  const double sr = kSampleRate;
  const bool tail = FlushResampled();
  if (impl_->opt.input_mode == "auto" && impl_->auto_mode.empty()) DecideAutoInput(true);
  FlushChannelInput();
  for (auto& c : impl_->channels) FlushChannel(*c, sr);
  const bool ok = Drain();
  /* the text worker: every final's 正文 / correction is out (and in the
   * transcript) before Flush returns, so an export right after is complete.
   * Bounded: the text worker on a slow CPU may lag; its events then still arrive later. */
  if (correction_ && impl_->opt.flush_text_timeout_sec > 0.0) correction_->WaitFor(impl_->opt.flush_text_timeout_sec);
  if (diarizer_ || impl_->separate) {
    auto lock = WorkLock();
    EmitTurns(impl_->merger.CloseOpen());
    if (diarizer_ && impl_->opt.relabel_on_flush) Relabel();
  }
  const bool reset = Reset();
#if SHERPA_EMBED_ASR_HAS_SHERPA
  /* the stream is over: what its longest pieces needed goes back to the system */
  if (const auto rec = impl_->Asr(nullptr)) rec->ReleaseMemory();
  for (const auto& l : impl_->langs)
    if (l.rec) l.rec->ReleaseMemory();
#endif
  return reset && ok && tail;
}

bool Engine::Reset() {
  if (!impl_) return false;
  Drain(); /* python reset: drain, or replace a failed back-end */
  queue_.ClearError();
  auto lock = WorkLock();
  if (diarizer_) { /* the next stream sees what was enrolled / deleted meanwhile (asr_voiceprint_db_*) */
    std::string verr;
    diarizer_->ReloadVoiceprint(&verr);
  }
  /* the next stream starts after this one on the session axis (A3): after its
   * last sample, not its last whole VAD window (up to 32 ms earlier) */
  if (stream_open_) {
    session_end_ = std::max(session_end_, time_offset_ + static_cast<double>(impl_->Ch(0).ring.End()) / kSampleRate);
    stream_open_ = false;
  }
  /* a new stream may come with another channel count (or one channel) */
  if (impl_->channels.size() > 1) impl_->channels.resize(1);
  impl_->Ch(0).index = -1;
  impl_->Ch(0).speaker.clear();
  impl_->Ch(0).fixed_speaker = false;
  impl_->Ch(0).gate.Clear();
  impl_->separate = false;
  impl_->by_voice = false;
  impl_->iva = OnlineAuxIva{};
  impl_->gated.clear();
  impl_->auto_mode.clear(); /* the next stream may come from other microphones */
  impl_->auto_buf.clear();
  impl_->auto_checked = 0;
  impl_->polarity.Clear();
  impl_->resamplers.clear();
  for (auto& c : impl_->channels) {
    static_cast<StreamState&>(*c) = StreamState{};
    c->ring.Clear();
    c->covered = 0; /* the ring restarts at sample 0 */
    c->rescuing = false;
    c->vad_pending.clear(); /* vad_fed restarts at 0 with the ring */
#if SHERPA_EMBED_ASR_HAS_SHERPA
    if (c->vad) SherpaOnnxVoiceActivityDetectorReset(c->vad);
#endif
  }
  /* the conditioner keeps its levels across streams (Flush ends a stream; the
   * input is usually the same microphone, and the gain re-adapts in ~2 s
   * when it is not) */
  impl_->merger.Clear();
  /* The stream clock restarts at sample 0: window embeddings cached under the
   * old positions would hit for different audio. */
  if (diarizer_) diarizer_->ClearEmbedCache();
  return true;
}

}  // namespace sherpa_embed_asr

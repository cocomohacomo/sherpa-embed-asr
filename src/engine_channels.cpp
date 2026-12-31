/**
 * @file engine_channels.cpp
 * @brief Engine: several input channels (docs/MULTICHANNEL_PLAN.md stage 2).
 *        input_mode=mix sums them into today's single-channel path;
 *        input_mode=separate gates each channel to its own speaker and
 *        transcribes it on its own (speaker = channel).
 */
#include "engine_impl.hpp"
#include "error_code.hpp"

#include <complex>

namespace sherpa_embed_asr {

namespace {

[[maybe_unused]] std::vector<std::string> SplitSpeakers(const std::string& s) {
  std::vector<std::string> out;
  std::string cur;
  for (char c : s) {
    if (c == ',') {
      out.push_back(TrimAscii(cur));
      cur.clear();
    } else {
      cur += c;
    }
  }
  if (!cur.empty() || !out.empty()) out.push_back(TrimAscii(cur));
  return out;
}

float FrameDb(const float* x, int32_t n) {
  double e = 0.0;
  for (int32_t i = 0; i < n; ++i) e += static_cast<double>(x[i]) * x[i];
  return static_cast<float>(10.0 * std::log10(e / std::max(1, n) + 1e-12));
}

/* input_mode=auto: on sampled speech frames of the held input, the level gap
 * between the loudest and the next channel (median, dB), the delay of that
 * top pair (GCC-PHAT median), and coherence (mean magnitude-squared coherence
 * 200-3000 Hz) of the most frequent top-two channel pairs. The pair set is
 * bounded to 16 at high channel counts. One microphone per speaker: a large
 * gap and incoherent channels; a stereo recorder (XY / ORTF) or one
 * microphone on two channels: coherent. */
int32_t AnalyzeInput(const std::vector<std::vector<float>>& x, double* gap_db, double* coh, double* lag_ms) {
  constexpr int32_t N = 512, H = 256;
  constexpr size_t kMaxAnalysisFrames = 256;
  constexpr size_t kMaxCoherencePairs = 16;
  const size_t C = x.size();
  const int64_t total_frames = x.empty() || x[0].size() < N
                                   ? 0
                                   : static_cast<int64_t>((x[0].size() - N) / H + 1);
  *gap_db = 0.0;
  *coh = 1.0;
  *lag_ms = 0.0;
  if (total_frames <= 0 || C < 2) return 0;

  /* Auto mode holds at most 20 seconds. Analyze a uniform sample of at most
   * 256 frames, rather than rescanning every 16 ms frame on every check.
   * stride restores the approximate full-stream speech-frame count. */
  const int32_t stride = static_cast<int32_t>(
      std::max<int64_t>(1, (total_frames + static_cast<int64_t>(kMaxAnalysisFrames) - 1) /
                              static_cast<int64_t>(kMaxAnalysisFrames)));
  std::vector<int32_t> sampled_frames;
  sampled_frames.reserve(kMaxAnalysisFrames);
  for (int64_t f = 0; f < total_frames; f += stride)
    sampled_frames.push_back(static_cast<int32_t>(f));

  const size_t F = sampled_frames.size();
  std::vector<std::vector<float>> db(C, std::vector<float>(F));
  std::vector<float> mx(F, -120.f);
  for (size_t c = 0; c < C; ++c) {
    for (size_t i = 0; i < F; ++i) {
      const size_t at = static_cast<size_t>(sampled_frames[i]) * H;
      db[c][i] = FrameDb(x[c].data() + at, N);
      mx[i] = std::max(mx[i], db[c][i]);
    }
  }

  std::vector<float> v = mx;
  std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 10), v.end());
  const float floor = v[v.size() / 10];
  const double floor_p = std::pow(10.0, floor / 10.0);
  std::vector<size_t> speech;
  speech.reserve(F);
  std::vector<float> gaps;
  gaps.reserve(F);
  std::vector<std::pair<size_t, size_t>> top2;
  top2.reserve(F);
  std::vector<uint32_t> pair_counts(C * C, 0);
  for (size_t i = 0; i < F; ++i) {
    const double excess = std::pow(10.0, mx[i] / 10.0) - floor_p;
    if (!(excess > floor_p * std::pow(10.0, 0.6) && mx[i] > -60.f)) continue;
    speech.push_back(i);
    float a = -200.f, b = -200.f;
    size_t ia = 0, ib = 0;
    for (size_t c = 0; c < C; ++c) {
      const float d = db[c][i];
      if (d > a) {
        b = a;
        ib = ia;
        a = d;
        ia = c;
      } else if (d > b) {
        b = d;
        ib = c;
      }
    }
    gaps.push_back(a - b);
    top2.emplace_back(ia, ib);
    ++pair_counts[ia * C + ib];
    ++pair_counts[ib * C + ia];
  }
  if (speech.empty()) return 0;
  std::nth_element(gaps.begin(), gaps.begin() + static_cast<std::ptrdiff_t>(gaps.size() / 2), gaps.end());
  *gap_db = gaps[gaps.size() / 2];

  /* Only channel pairs that repeatedly compete for the two loudest positions
   * can influence the decision. Keeping the 16 most frequent pairs bounds
   * cross-spectrum storage and work at high channel counts. */
  struct PairCount {
    size_t a, b;
    uint32_t count;
  };
  std::vector<PairCount> candidates;
  for (size_t a = 0; a < C; ++a)
    for (size_t b = a + 1; b < C; ++b) {
      const uint32_t n = pair_counts[a * C + b];
      if (n) candidates.push_back({a, b, n});
    }
  const size_t pair_n = std::min(kMaxCoherencePairs, candidates.size());
  std::partial_sort(candidates.begin(), candidates.begin() + static_cast<std::ptrdiff_t>(pair_n), candidates.end(),
                    [](const PairCount& a, const PairCount& b) {
                      if (a.count != b.count) return a.count > b.count;
                      if (a.a != b.a) return a.a < b.a;
                      return a.b < b.b;
                    });
  candidates.resize(pair_n);

  constexpr int32_t B = N / 2 + 1;
  const int32_t lo = 200 * N / 16000, hi = 3000 * N / 16000;
  std::vector<float> win(N);
  for (int32_t i = 0; i < N; ++i)
    win[static_cast<size_t>(i)] =
        static_cast<float>(0.5 - 0.5 * std::cos(2.0 * 3.14159265358979323846 * i / N));
  std::vector<std::vector<std::complex<float>>> spec(C, std::vector<std::complex<float>>(N));
  std::vector<std::vector<double>> pxx(C, std::vector<double>(B, 0.0));
  std::vector<std::vector<std::complex<double>>> pxy(
      candidates.size(), std::vector<std::complex<double>>(B, {0.0, 0.0}));

  /* GCC-PHAT still uses each frame's loudest pair; coherence accumulates only
   * for the bounded set of candidate pairs, over the same sampled speech set. */
  std::vector<float> lags;
  std::vector<std::complex<float>> cross(N);
  constexpr int32_t kMaxLag = 160; /* 10 ms */
  for (size_t si = 0; si < speech.size(); ++si) {
    const int32_t f = sampled_frames[speech[si]];
    for (size_t c = 0; c < C; ++c) {
      const size_t at = static_cast<size_t>(f) * H;
      for (int32_t i = 0; i < N; ++i)
        spec[c][static_cast<size_t>(i)] = {x[c][at + static_cast<size_t>(i)] * win[static_cast<size_t>(i)], 0.f};
      Fft(spec[c], false);
      for (int32_t b = lo; b <= hi; ++b) pxx[c][static_cast<size_t>(b)] += std::norm(spec[c][static_cast<size_t>(b)]);
    }
    const auto& sa = spec[top2[si].first];
    const auto& sb = spec[top2[si].second];
    for (int32_t b = 0; b < N; ++b) {
      const std::complex<float> r = sa[static_cast<size_t>(b)] * std::conj(sb[static_cast<size_t>(b)]);
      const float m = std::abs(r);
      cross[static_cast<size_t>(b)] = m > 1e-20f ? r / m : std::complex<float>(0.f, 0.f);
    }
    Fft(cross, true);
    int32_t best_k = 0;
    float best_v = -1.f, sum = 0.f;
    for (int32_t k = -kMaxLag; k <= kMaxLag; ++k) {
      const float value = cross[static_cast<size_t>((k + N) % N)].real();
      sum += std::fabs(value);
      if (value > best_v) {
        best_v = value;
        best_k = k;
      }
    }
    if (best_v > 3.f * sum / (2 * kMaxLag + 1)) lags.push_back(std::fabs(static_cast<float>(best_k)));

    for (size_t p = 0; p < candidates.size(); ++p) {
      const auto& pair = candidates[p];
      const auto& a = spec[pair.a];
      const auto& b = spec[pair.b];
      for (int32_t bin = lo; bin <= hi; ++bin)
        pxy[p][static_cast<size_t>(bin)] +=
            std::complex<double>(a[static_cast<size_t>(bin)]) *
            std::conj(std::complex<double>(b[static_cast<size_t>(bin)]));
    }
  }

  double best = 0.0;
  for (size_t p = 0; p < candidates.size(); ++p) {
    const auto& pair = candidates[p];
    double mean = 0.0;
    for (int32_t bin = lo; bin <= hi; ++bin)
      mean += std::norm(pxy[p][static_cast<size_t>(bin)]) /
              (pxx[pair.a][static_cast<size_t>(bin)] * pxx[pair.b][static_cast<size_t>(bin)] + 1e-30);
    best = std::max(best, mean / (hi - lo + 1));
  }
  *coh = best;
  if (!lags.empty()) {
    std::nth_element(lags.begin(), lags.begin() + static_cast<std::ptrdiff_t>(lags.size() / 2), lags.end());
    *lag_ms = lags[lags.size() / 2] / 16.0;
  }
  return static_cast<int32_t>(std::min<int64_t>(
      std::numeric_limits<int32_t>::max(), static_cast<int64_t>(speech.size()) * stride));
}

}  // namespace

bool Engine::Impl::InitChannel(ChannelState& c) {
#if SHERPA_EMBED_ASR_HAS_SHERPA
  if (c.vad) SherpaOnnxDestroyVoiceActivityDetector(c.vad);
  c.vad = SherpaOnnxCreateVoiceActivityDetector(&vad_config, vad_buffer_sec);
  if (!c.vad) return false;
#endif
  c.ring.SetCapacity(ring_capacity);
  if (cond_on) {
    c.conditioner.Init(cond_params);
    c.vad_split = vad_split;
  }
  return true;
}

bool Engine::SetupChannels(int32_t n_ch, [[maybe_unused]] bool xtc) {
#if SHERPA_EMBED_ASR_HAS_SHERPA
  const std::vector<std::string> names = SplitSpeakers(impl_->opt.channel_speakers);
  while (static_cast<int32_t>(impl_->channels.size()) < n_ch) {
    auto c = std::make_unique<ChannelState>();
    if (!impl_->InitChannel(*c)) {
      SetLastError("Failed to create Silero VAD for a channel");
      return false;
    }
    impl_->channels.push_back(std::move(c));
  }
  for (int32_t k = 0; k < n_ch; ++k) {
    ChannelState& c = impl_->Ch(static_cast<size_t>(k));
    c.index = k;
    c.speaker = k < static_cast<int32_t>(names.size()) && !names[static_cast<size_t>(k)].empty()
                    ? names[static_cast<size_t>(k)]
                    : "ch_" + std::to_string(k);
    c.fixed_speaker = false;
    c.gate.Clear();
  }
  impl_->gated.assign(static_cast<size_t>(n_ch), {});
  impl_->xtc_out.assign(static_cast<size_t>(n_ch), {});
  impl_->gate_det.Init(n_ch, ChannelGate::kEnvFrames, 100);
  if (xtc) impl_->xtc.Init(n_ch, 32, 0.3f, static_cast<float>(impl_->opt.channel_gate_db));
  else impl_->xtc = CrosstalkCanceller{};
  impl_->separate = true;
  return true;
#else
  (void)n_ch;
  return false;
#endif
}

int32_t Engine::InputRateError(int32_t rate) const {
  if (rate != 0 && (rate < InputResampler::kMinRate || rate > InputResampler::kMaxRate)) return ASR_ERR_INVALID_ARGUMENT;
  const bool open = stream_open_ || impl_->separate || !impl_->auto_buf.empty() || !impl_->resamplers.empty();
  return open && rate != impl_->opt.input_sample_rate ? ASR_ERR_BUSY : ASR_OK;
}

/* Between streams (InputRateError), or at Init. 0: the config's. */
bool Engine::SetInputRate(int32_t rate) {
  if (rate == 0) rate = impl_->config.sample_rate;
  if (rate == 0) rate = InputResampler::kOutRate;
  if (rate == impl_->input_rate) return true;
  impl_->input_rate = rate;
  impl_->resample_filter = rate == InputResampler::kOutRate ? nullptr : InputResampler::Design(rate);
  return true;
}

/* At most 1 s at a time: the 16 kHz copy stays small whatever the push. */
bool Engine::PushResampled(const float* const* channels, int32_t n_ch, int32_t n) {
  auto& rs = impl_->resamplers;
  if (rs.empty()) {
    rs.assign(static_cast<size_t>(n_ch), InputResampler(impl_->resample_filter));
    impl_->resampled.assign(static_cast<size_t>(n_ch), {});
    impl_->sanitized.resize(static_cast<size_t>(n_ch));
  } else if (static_cast<int32_t>(rs.size()) != n_ch) {
    SetLastError("push: the channel count changed (" + std::to_string(rs.size()) + " -> " + std::to_string(n_ch) +
                     "); reset or flush first", ASR_ERR_BUSY);
    return false;
  }
  std::vector<const float*> ptr(static_cast<size_t>(n_ch));
  for (int64_t at = 0; at < n; at += impl_->input_rate) {
    const int32_t m = static_cast<int32_t>(std::min<int64_t>(impl_->input_rate, n - at));
    for (size_t k = 0; k < rs.size(); ++k) {
      auto& out = impl_->resampled[k];
      out.clear();
      /* before the filter: a NaN would spread over its length */
      rs[k].Push(RepairSamples(channels[k] + at, m, &impl_->sanitized[k], &stats_input_repaired_), m, &out);
      for (float& v : out) v = std::max(-1.f, std::min(1.f, v)); /* a full-scale edge overshoots: not "repaired" */
      ptr[k] = out.data();
    }
    const int32_t got = static_cast<int32_t>(impl_->resampled[0].size());
    if (got == 0) continue; /* less than one 16 kHz sample yet */
    if (!(n_ch == 1 ? PushPcm16k(ptr[0], got) : PushChannels16k(ptr.data(), n_ch, got))) return false;
  }
  return true;
}

/* Flush: the last half filter of every channel. */
bool Engine::FlushResampled() {
  auto& rs = impl_->resamplers;
  if (rs.empty()) return true;
  std::vector<const float*> ptr(rs.size());
  for (size_t k = 0; k < rs.size(); ++k) {
    auto& out = impl_->resampled[k];
    out.clear();
    rs[k].Flush(&out);
    for (float& v : out) v = std::max(-1.f, std::min(1.f, v));
    ptr[k] = out.data();
  }
  const int32_t n_ch = static_cast<int32_t>(rs.size()), got = static_cast<int32_t>(impl_->resampled[0].size());
  rs.clear();
  if (got == 0) return true;
  return n_ch == 1 ? PushPcm16k(ptr[0], got) : PushChannels16k(ptr.data(), n_ch, got);
}

bool Engine::PushChannels(const float* const* channels, int32_t n_ch, int32_t n) {
  if (!impl_ || !channels || n_ch <= 0 || n <= 0) {
    SetLastError("PushChannels: invalid state or empty input", ASR_ERR_INVALID_ARGUMENT);
    return false;
  }
  if (n_ch > kMaxInputChannels) { /* each channel owns a VAD, ring and conditioner */
    SetLastError("PushChannels: at most " + std::to_string(kMaxInputChannels) + " channels",
                 ASR_ERR_INVALID_ARGUMENT);
    return false;
  }
  for (int32_t k = 0; k < n_ch; ++k)
    if (!channels[k]) {
      SetLastError("PushChannels: null channel", ASR_ERR_INVALID_ARGUMENT);
      return false;
    }
  if (impl_->resample_filter) return PushResampled(channels, n_ch, n);
  return n_ch == 1 ? PushPcm16k(channels[0], n) : PushChannels16k(channels, n_ch, n);
}

bool Engine::PushChannels16k(const float* const* channels, int32_t n_ch, int32_t n) {
  /* Each channel goes through PushChannel in turn: one huge push ran
   * channel 0 to its end before channel 1 started (finals out of order,
   * cross-channel turns and gates off), and input_mode=auto decided on
   * the whole push. Feed all channels together in 1 s frames, as a live
   * host does (PushChannel's own piece size). */
  constexpr int32_t kFrame = static_cast<int32_t>(kSampleRate);
  if (n > kFrame) {
    std::vector<const float*> p(static_cast<size_t>(n_ch));
    for (int64_t at = 0; at < n; at += kFrame) { /* int64: no overflow near INT32_MAX */
      for (int32_t k = 0; k < n_ch; ++k) p[static_cast<size_t>(k)] = channels[k] + at;
      if (!PushChannels16k(p.data(), n_ch, static_cast<int32_t>(std::min<int64_t>(kFrame, n - at)))) return false;
    }
    return true;
  }
  /* before the canceller, the demixer and the gate: a NaN / Inf would stay in their adaptive state */
  impl_->sanitized.resize(static_cast<size_t>(n_ch));
  std::vector<const float*> clean(static_cast<size_t>(n_ch));
  for (int32_t k = 0; k < n_ch; ++k)
    clean[static_cast<size_t>(k)] =
        RepairSamples(channels[k], n, &impl_->sanitized[static_cast<size_t>(k)], &stats_input_repaired_);
  channels = clean.data();
  if (impl_->opt.input_mode == "auto" && impl_->auto_mode.empty()) {
    if (!impl_->auto_buf.empty() && static_cast<int32_t>(impl_->auto_buf.size()) != n_ch) {
      SetLastError("PushChannels: the channel count changed; reset first", ASR_ERR_BUSY);
      return false;
    }
    impl_->auto_buf.resize(static_cast<size_t>(n_ch));
    for (int32_t k = 0; k < n_ch; ++k)
      impl_->auto_buf[static_cast<size_t>(k)].insert(impl_->auto_buf[static_cast<size_t>(k)].end(), channels[k], channels[k] + n);
    return DecideAutoInput(false);
  }
  const std::string& m = impl_->opt.input_mode == "auto" ? impl_->auto_mode : impl_->opt.input_mode;
  return PushChannelsAs(m == "separate" ? 1 : (m == "array" ? 2 : 0), channels, n_ch, n);
}

/* input_mode=auto: decide once ~3 s of speech (or 20 s of input, or a
 * flush) is held, then replay the held input on the chosen path. Unsure
 * means mix: today's path, never a wrong speaker = channel. */
bool Engine::DecideAutoInput(bool force) {
  if (impl_->auto_buf.empty() || impl_->auto_buf[0].empty()) return true;
  const size_t len = impl_->auto_buf[0].size();
  /* every 0.5 s; every 2 s with many channels, where one look costs more */
  const size_t every = impl_->auto_buf.size() <= 4 ? kSampleRate / 2 : 2 * kSampleRate;
  if (!force && len < impl_->auto_checked + every) return true;
  impl_->auto_checked = len;
  double gap = 0.0, coh = 1.0, lag = 0.0;
  const int32_t speech = AnalyzeInput(impl_->auto_buf, &gap, &coh, &lag); /* 16 ms frames */
  const bool enough = speech >= 190 || len >= static_cast<size_t>(20 * kSampleRate);
  if (!enough && !force) return true;
  /* one microphone per speaker: each voice louder in one channel and the
   * channels far apart (the leak arrives >= 1.5 ms late; a stereo recorder
   * or a laptop: under 0.9 ms), or much louder and unrelated (reverberant
   * leak). Unsure: mix (scripts: docs/MULTICHANNEL_PLAN.md stage 3). */
  const bool separate = speech >= 60 && ((gap >= 4.0 && lag >= 1.5) || (gap >= 6.0 && coh < 0.2));
  /* two microphones of one device, about 5 to 30 cm apart: the voices are
   * not apart in level, but the pair is far from one signal (coherence
   * 200-3000 Hz: 0.35-0.70; 2 cm 0.87-0.93, where separating made it worse;
   * a channel copied to both sides ~1). Separated by AuxIVA when the
   * speakers can be told by voice (diarization on); else the mean (§1e).
   * Only when asked for (input_auto_array): one person alone in front of
   * such a pair looks the same here, and the array lost half the words (§4). */
  const bool array = !separate && speech >= 60 && impl_->auto_buf.size() == 2 && coh < 0.8 &&
                     impl_->opt.input_auto_array && diarizer_;
  const int mode = separate ? 1 : (array ? 2 : 0);
  impl_->auto_mode = separate ? "separate" : (array ? "array" : "mix");
  {
    std::lock_guard<std::mutex> lock(impl_->audio_stats_mu);
    impl_->input_mode_used = separate ? "separate" : (array ? "array" : "mix");
    impl_->input_level_diff_db = gap;
    impl_->input_coherence = coh;
    impl_->input_lag_ms = lag;
  }
  std::vector<std::vector<float>> held;
  held.swap(impl_->auto_buf);
  impl_->auto_checked = 0;
  std::vector<const float*> ptr;
  for (const auto& h : held) ptr.push_back(h.data());
  /* the stream's clock: its first sample was captured when the hold began */
  if (!stream_open_) OpenStream(static_cast<int32_t>(held[0].size()));
  /* replay in push-sized blocks (partials and commits run as live) */
  const int32_t n_ch = static_cast<int32_t>(held.size());
  const int32_t total = static_cast<int32_t>(held[0].size());
  for (int32_t i = 0; i < total; i += 1600) {
    std::vector<const float*> p(ptr);
    for (auto& q : p) q += i;
    if (!PushChannelsAs(mode, p.data(), n_ch, std::min(1600, total - i))) return false;
  }
  return true;
}

bool Engine::PushChannelsAs(int mode, const float* const* channels, int32_t n_ch, int32_t n) {
  /* array needs two channels and speakers by voice; otherwise today's mean */
  if (mode == 2 && (n_ch != 2 || !diarizer_)) mode = 0;
  {
    std::lock_guard<std::mutex> lock(impl_->audio_stats_mu);
    impl_->input_channels = n_ch;
    if (impl_->opt.input_mode != "auto") impl_->input_mode_used = mode == 1 ? "separate" : (mode == 2 ? "array" : "mix");
  }
  if (mode == 0) {
    /* mix: the channels' mean, today's single-channel path */
    impl_->mix_buf.assign(static_cast<size_t>(n), 0.f);
    const float w = 1.f / static_cast<float>(n_ch);
    double pc = 0.0, pm = 0.0;
    for (int32_t k = 0; k < n_ch; ++k)
      for (int32_t i = 0; i < n; ++i) pc += static_cast<double>(channels[k][i]) * channels[k][i];
    impl_->polarity.Add(channels, n_ch, n, w, impl_->mix_buf.data());
    {
      std::lock_guard<std::mutex> lock(impl_->audio_stats_mu);
      impl_->input_inverted = impl_->polarity.Inverted();
    }
    for (int32_t i = 0; i < n; ++i) pm += static_cast<double>(impl_->mix_buf[static_cast<size_t>(i)]) * impl_->mix_buf[static_cast<size_t>(i)];
    pc /= static_cast<double>(n_ch) * n;
    pm /= n;
    /* channels that cancel in the mean and were not turned over: well below even
     * unrelated channels' mean (pc / n_ch) while the channels carry sound.
     * Counted (stats_json mix_cancelled_sec): use input_mode=separate or
     * fix the wiring */
    if (pc > 1e-5 && pm < pc / (4.0 * n_ch)) stats_mix_cancelled_ += n;
    return PushPcm16k(impl_->mix_buf.data(), n);
  }
#if !SHERPA_EMBED_ASR_HAS_SHERPA
  SetLastError("Built without sherpa-onnx", ASR_ERR_UNSUPPORTED);
  return false;
#else
  if (!impl_->Ch(0).vad || !impl_->asr) {
    SetLastError("Engine not initialized", ASR_ERR_NOT_READY);
    return false;
  }
  if (async_ && WorkerFailed()) return false;
  if (!impl_->separate) {
    if (impl_->Ch(0).ring.End() > 0) { /* the worker may still finalize this stream's channel 0 */
      SetLastError("PushChannels: the stream started with push_pcm; reset or flush first", ASR_ERR_BUSY);
      return false;
    }
    /* StatsSnapshot takes WorkLock with try_to_lock before reading
     * channels[0].conditioner. Serialize the vector growth with that read;
     * the long-running per-channel push below remains outside this lock. */
    {
      auto channels_lock = WorkLock();
      if (!SetupChannels(n_ch, mode == 1 && impl_->opt.channel_xtc)) return false;
      if (mode == 1)
        for (int32_t k = 0; k < std::min(n_ch, impl_->opt.channel_fixed_speakers); ++k)
          impl_->Ch(static_cast<size_t>(k)).fixed_speaker = true;
    }
    if (mode == 2) {
      impl_->iva.Init();
      impl_->iva_out.assign(2, {});
      impl_->by_voice = true;
    }
  } else if (static_cast<int32_t>(impl_->gated.size()) != n_ch) {
    SetLastError("PushChannels: the channel count changed (" + std::to_string(impl_->gated.size()) + " -> " +
                 std::to_string(n_ch) + "); reset first", ASR_ERR_BUSY);
    return false;
  }
  if (!stream_open_) OpenStream(n);
  if (impl_->opt.session_audio) impl_->session_audio.AppendMean(channels, n_ch, n);
  if (impl_->iva.Active()) {
    /* array: demix first; the gate then keeps each output to what stands out in it */
    impl_->iva.Push(channels, n, &impl_->iva_out);
    for (int32_t k = 0; k < 2; ++k) {
      auto& p = impl_->Ch(static_cast<size_t>(k)).gate.pending;
      auto& o = impl_->iva_out[static_cast<size_t>(k)];
      p.insert(p.end(), o.begin(), o.end());
      o.clear();
    }
  } else if (impl_->xtc.Active()) {
    /* cross-talk cancellation first: the gate then sees far less leak */
    impl_->xtc.Push(channels, n, &impl_->xtc_out);
    for (int32_t k = 0; k < n_ch; ++k) {
      auto& p = impl_->Ch(static_cast<size_t>(k)).gate.pending;
      auto& o = impl_->xtc_out[static_cast<size_t>(k)];
      p.insert(p.end(), o.begin(), o.end());
      o.clear();
    }
  } else {
    for (int32_t k = 0; k < n_ch; ++k) {
      auto& p = impl_->Ch(static_cast<size_t>(k)).gate.pending;
      p.insert(p.end(), channels[k], channels[k] + n);
    }
  }
  GateFrames();
  return PushGated();
#endif
}

bool Engine::PushGated() {
  for (size_t k = 0; k < impl_->gated.size(); ++k) {
    auto& out = impl_->gated[k];
    if (out.empty()) continue;
    if (!PushChannel(impl_->Ch(k), out.data(), static_cast<int32_t>(out.size()))) return false;
    out.clear();
  }
  return true;
}

/* Flush: the canceller's held tail through the gate (the rest of a frame
 * is pushed by FlushChannel). */
void Engine::FlushChannelInput() {
  if (impl_->separate && impl_->iva.Active()) {
    impl_->iva.Flush(&impl_->iva_out);
    for (size_t k = 0; k < impl_->gated.size() && k < impl_->iva_out.size(); ++k) {
      auto& p = impl_->Ch(k).gate.pending;
      auto& o = impl_->iva_out[k];
      p.insert(p.end(), o.begin(), o.end());
      o.clear();
    }
    GateFrames();
    PushGated();
    return;
  }
  if (!impl_->separate || !impl_->xtc.Active()) return;
  impl_->xtc.Flush(&impl_->xtc_out);
  for (size_t k = 0; k < impl_->gated.size(); ++k) {
    auto& p = impl_->Ch(k).gate.pending;
    auto& o = impl_->xtc_out[k];
    p.insert(p.end(), o.begin(), o.end());
    o.clear();
  }
  GateFrames();
  PushGated();
}

/* Whole 10 ms frames of every channel's pending input -> impl_->gated. */
void Engine::GateFrames() {
  constexpr int32_t F = ChannelGate::kFrame;
  const size_t C = impl_->gated.size();
  if (C == 0) return;
  size_t avail = SIZE_MAX;
  for (size_t k = 0; k < C; ++k) avail = std::min(avail, impl_->Ch(k).gate.pending.size());
  const size_t frames = avail / F;
  if (frames == 0) return;
  const float delta = static_cast<float>(impl_->opt.channel_gate_db);
  const int32_t hang = std::max(0, static_cast<int32_t>(std::lround(impl_->opt.channel_hold_sec * 100.0)));
  const float ramp = 1.f / (3.f * F); /* 30 ms from closed to open */
  std::vector<float> db(C);
  std::vector<uint8_t> own_flags(C);
  for (size_t f = 0; f < frames; ++f) {
    for (size_t k = 0; k < C; ++k) db[k] = FrameDb(impl_->Ch(k).gate.pending.data() + f * F, F);
    impl_->gate_det.Update(db.data(), delta, own_flags.data());
    for (size_t k = 0; k < C; ++k) {
      ChannelGate& g = impl_->Ch(k).gate;
      const bool own = own_flags[k] != 0;
      if (own) {
        g.hold = hang;
      } else if (g.hold > 0) {
        --g.hold;
      }
      const float target = (own || g.hold > 0) ? 1.f : 0.f;
      if (g.hist_db.size() >= 12000) { /* 2 minutes of history for the share check */
        g.hist_db.erase(g.hist_db.begin(), g.hist_db.begin() + 6000);
        g.hist_own.erase(g.hist_own.begin(), g.hist_own.begin() + 6000);
        g.hist_open.erase(g.hist_open.begin(), g.hist_open.begin() + 6000);
        g.hist_from += 6000;
      }
      g.hist_db.push_back(db[k]);
      g.hist_own.push_back(own ? 1 : 0);
      g.hist_open.push_back(target > 0.f || g.gain > 0.f ? 1 : 0);
      ++g.frames;
      auto& out = impl_->gated[k];
      const float* x = g.pending.data() + f * F;
      for (int32_t i = 0; i < F; ++i) {
        g.gain = target > g.gain ? std::min(target, g.gain + ramp) : std::max(target, g.gain - ramp);
        g.dither = g.dither * 1664525u + 1013904223u;
        const float d = (static_cast<float>(g.dither >> 8) / 16777216.f - 0.5f) * 1.1e-3f; /* ~ -70 dBFS */
        out.push_back(x[i] * g.gain + d * (1.f - g.gain));
      }
    }
  }
  for (size_t k = 0; k < C; ++k) {
    auto& p = impl_->Ch(k).gate.pending;
    p.erase(p.begin(), p.begin() + static_cast<std::ptrdiff_t>(frames * F));
  }
}

}  // namespace sherpa_embed_asr

/**
 * @file engine_channels.cpp
 * @brief Engine: several input channels (docs/MULTICHANNEL_PLAN.md stage 2).
 *        input_mode=mix sums them into today's single-channel path;
 *        input_mode=separate gates each channel to its own speaker and
 *        transcribes it on its own (speaker = channel).
 */
#include "engine_impl.hpp"

namespace sherpa_embed_asr {

namespace {

std::vector<std::string> SplitSpeakers(const std::string& s) {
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

}  // namespace

bool Engine::SetupChannels(int32_t n_ch) {
#if SHERPA_EMBED_ASR_HAS_SHERPA
  const std::vector<std::string> names = SplitSpeakers(impl_->opt.channel_speakers);
  while (static_cast<int32_t>(impl_->channels.size()) < n_ch) {
    auto c = std::make_unique<ChannelState>();
    c->vad = SherpaOnnxCreateVoiceActivityDetector(&impl_->vad_config, impl_->vad_buffer_sec);
    if (!c->vad) {
      SetLastError("Failed to create Silero VAD for a channel");
      return false;
    }
    c->ring.SetCapacity(impl_->ring_capacity);
    if (impl_->cond_on) {
      c->conditioner.Init(impl_->cond_params);
      c->vad_split = impl_->Ch(0).vad_split;
    }
    impl_->channels.push_back(std::move(c));
  }
  for (int32_t k = 0; k < n_ch; ++k) {
    ChannelState& c = impl_->Ch(static_cast<size_t>(k));
    c.index = k;
    c.speaker = k < static_cast<int32_t>(names.size()) && !names[static_cast<size_t>(k)].empty()
                    ? names[static_cast<size_t>(k)]
                    : "ch_" + std::to_string(k);
    c.gate.Clear();
  }
  impl_->gated.assign(static_cast<size_t>(n_ch), {});
  impl_->xtc_out.assign(static_cast<size_t>(n_ch), {});
  impl_->gate_det.Init(n_ch, ChannelGate::kEnvFrames, 100);
  if (impl_->opt.channel_xtc) impl_->xtc.Init(n_ch, 32, 0.3f, static_cast<float>(impl_->opt.channel_gate_db));
  else impl_->xtc = CrosstalkCanceller{};
  impl_->separate = true;
  return true;
#else
  (void)n_ch;
  return false;
#endif
}

bool Engine::PushChannels(const float* const* channels, int32_t n_ch, int32_t n) {
  if (!impl_ || !channels || n_ch <= 0 || n <= 0) {
    SetLastError("PushChannels: invalid state or empty input");
    return false;
  }
  for (int32_t k = 0; k < n_ch; ++k)
    if (!channels[k]) {
      SetLastError("PushChannels: null channel");
      return false;
    }
  if (n_ch == 1) return PushPcm(channels[0], n);
  if (impl_->opt.input_mode != "separate") {
    /* mix: the channels' mean, today's single-channel path */
    impl_->mix_buf.assign(static_cast<size_t>(n), 0.f);
    const float w = 1.f / static_cast<float>(n_ch);
    for (int32_t k = 0; k < n_ch; ++k)
      for (int32_t i = 0; i < n; ++i) impl_->mix_buf[static_cast<size_t>(i)] += channels[k][i] * w;
    return PushPcm(impl_->mix_buf.data(), n);
  }
#if !SHERPA_EMBED_ASR_HAS_SHERPA
  SetLastError("Built without sherpa-onnx");
  return false;
#else
  if (!impl_->Ch(0).vad || !impl_->asr) {
    SetLastError("Engine not initialized");
    return false;
  }
  if (async_ && WorkerFailed()) return false;
  if (!impl_->separate) {
    if (stream_open_) { /* the worker may still finalize this stream's channel 0 */
      SetLastError("PushChannels: the stream started with push_pcm; reset or flush first");
      return false;
    }
    if (!SetupChannels(n_ch)) return false;
  } else if (static_cast<int32_t>(impl_->gated.size()) != n_ch) {
    SetLastError("PushChannels: the channel count changed (" + std::to_string(impl_->gated.size()) + " -> " +
                 std::to_string(n_ch) + "); reset first");
    return false;
  }
  if (!stream_open_) OpenStream(n);
  if (impl_->xtc.Active()) {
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
        g.hist_from += 6000;
      }
      g.hist_db.push_back(db[k]);
      g.hist_own.push_back(own ? 1 : 0);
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

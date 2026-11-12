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

/* 10th percentile of the channel's levels over the last 10 s: its noise floor */
void UpdateFloor(ChannelGate& g, float db) {
  constexpr size_t kHist = 1000;
  if (g.floor_hist.size() < kHist) {
    g.floor_hist.push_back(db);
  } else {
    g.floor_hist[g.floor_pos] = db;
    g.floor_pos = (g.floor_pos + 1) % kHist;
  }
  if (!g.floor_set || g.frames % 25 == 0) {
    std::vector<float> v = g.floor_hist;
    const size_t k = v.size() / 10;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(k), v.end());
    g.floor_db = v[k];
    g.floor_set = true;
  }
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
    if (!SetupChannels(n_ch)) return false;
  } else if (static_cast<int32_t>(impl_->gated.size()) != n_ch) {
    SetLastError("PushChannels: the channel count changed (" + std::to_string(impl_->gated.size()) + " -> " +
                 std::to_string(n_ch) + "); reset first");
    return false;
  }
  if (!stream_open_) OpenStream(n);
  for (int32_t k = 0; k < n_ch; ++k) {
    auto& p = impl_->Ch(static_cast<size_t>(k)).gate.pending;
    p.insert(p.end(), channels[k], channels[k] + n);
  }
  GateFrames();
  for (int32_t k = 0; k < n_ch; ++k) {
    auto& out = impl_->gated[static_cast<size_t>(k)];
    if (out.empty()) continue;
    if (!PushChannel(impl_->Ch(static_cast<size_t>(k)), out.data(), static_cast<int32_t>(out.size()))) return false;
    out.clear();
  }
  return true;
#endif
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
  constexpr float kLeakInit = -9.f; /* before learning: about the fixed 3 dB window of the simulation */
  constexpr size_t kLeakHist = 2000;
  for (size_t k = 0; k < C; ++k) {
    ChannelGate& g = impl_->Ch(k).gate;
    if (g.leak.size() != C) {
      g.leak.assign(C, kLeakInit);
      g.leak_samples.assign(C, {});
      g.leak_pos.assign(C, 0);
    }
  }
  for (size_t f = 0; f < frames; ++f) {
    for (size_t k = 0; k < C; ++k) {
      ChannelGate& g = impl_->Ch(k).gate;
      db[k] = FrameDb(g.pending.data() + f * F, F);
      g.recent[g.recent_pos] = db[k];
      g.recent_pos = (g.recent_pos + 1) % ChannelGate::kEnvFrames;
      g.recent_max = *std::max_element(std::begin(g.recent), std::end(g.recent));
      UpdateFloor(g, db[k]);
    }
    /* leak learning: the loudest channel, clearly speaking -> what the
     * others hear of it */
    size_t top = 0;
    for (size_t k = 1; k < C; ++k)
      if (db[k] > db[top]) top = k;
    {
      const ChannelGate& gt = impl_->Ch(top).gate;
      if (gt.floor_set && db[top] > gt.floor_db + 25.f) {
        for (size_t k = 0; k < C; ++k) {
          if (k == top) continue;
          ChannelGate& g = impl_->Ch(k).gate;
          auto& v = g.leak_samples[top];
          const float d = std::min(0.f, db[k] - db[top]);
          if (v.size() < kLeakHist) {
            v.push_back(d);
          } else {
            v[g.leak_pos[top]] = d;
            g.leak_pos[top] = (g.leak_pos[top] + 1) % kLeakHist;
          }
          if (v.size() >= 100 && v.size() % 20 == 0) {
            std::vector<float> m = v;
            std::nth_element(m.begin(), m.begin() + static_cast<std::ptrdiff_t>(m.size() / 2), m.end());
            g.leak[top] = std::max(-40.f, m[m.size() / 2]);
          }
        }
      }
    }
    for (size_t k = 0; k < C; ++k) {
      ChannelGate& g = impl_->Ch(k).gate;
      float expect = -120.f; /* the others' voices as heard in this channel */
      for (size_t j = 0; j < C; ++j)
        if (j != k) expect = std::max(expect, impl_->Ch(j).gate.recent_max + g.leak[j]);
      const bool own = db[k] >= expect + delta && db[k] > g.floor_db + 15.f;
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

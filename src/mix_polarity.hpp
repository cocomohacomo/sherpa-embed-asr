/**
 * @file mix_polarity.hpp
 * @brief input_mode=mix: a channel wired in opposite phase to channel 0 (a
 *        balanced cable on a stereo input, one capsule reversed) cancels the
 *        voice in the mean. Finds such channels while the stream runs and
 *        turns them over (docs/MULTICHANNEL_PLAN.md §4). Internal.
 */
#ifndef SHERPA_EMBED_ASR_MIX_POLARITY_HPP_
#define SHERPA_EMBED_ASR_MIX_POLARITY_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace sherpa_embed_asr {

/*
 * Correlation of each channel with channel 0 over about the last 0.2 s, in
 * 10 ms frames counted from the stream's start (the pushes' sizes do not
 * matter). Below -0.8, and below -0.6 between the sample-to-sample
 * differences: the same signal upside down. The differences tell it from
 * two microphones a path of 1.5-2 ms apart, where a low voice alone is in
 * opposite phase for a moment. Above +0.5: not upside down. In between
 * (other voices, noise, a pause) nothing changes. While no channel is
 * turned the sum is the plain mean's, bit for bit.
 */
class MixPolarity {
 public:
  void Clear() {
    ch_.clear();
    pos_ = 0;
  }
  int32_t Inverted() const {
    int32_t n = 0;
    for (const auto& c : ch_) n += c.gain < 0.f;
    return n;
  }
  /* out (n zeros) += w * every channel */
  void Add(const float* const* x, int32_t n_ch, int32_t n, float w, float* out) {
    if (static_cast<int32_t>(ch_.size()) != n_ch) {
      Clear();
      ch_.resize(static_cast<size_t>(n_ch));
    }
    for (int32_t at = 0; at < n;) {
      const int32_t m = std::min(kFrame - pos_, n - at);
      const float last0 = ch_[0].last;
      for (int32_t k = 0; k < n_ch; ++k) {
        Ch& c = ch_[static_cast<size_t>(k)];
        const float *a = x[0] + at, *b = x[k] + at;
        float* o = out + at;
        if (c.from == 1.f && c.gain == 1.f) {
          for (int32_t i = 0; i < m; ++i) o[i] += b[i] * w;
        } else { /* over one frame from the old sign to the new */
          for (int32_t i = 0; i < m; ++i)
            o[i] += b[i] * w * (c.from + (c.gain - c.from) * (static_cast<float>(pos_ + i + 1) / kFrame));
        }
        double e = c.e, p = c.p, de = c.de, dp = c.dp;
        float la = last0, lb = c.last;
        for (int32_t i = 0; i < m; ++i) {
          const double u = a[i], v = b[i], du = u - la, dv = v - lb;
          e += v * v;
          p += u * v;
          de += dv * dv;
          dp += du * dv;
          la = a[i];
          lb = b[i];
        }
        c.e = e;
        c.p = p;
        c.de = de;
        c.dp = dp;
        c.last = lb;
      }
      at += m;
      pos_ += m;
      if (pos_ == kFrame) EndFrame();
    }
  }

 private:
  static constexpr int32_t kFrame = 160;
  static constexpr double kKeep = 0.95;               /* per frame: 0.2 s */
  static constexpr double kFloor = 3.0 * kFrame * 1e-7; /* 30 ms at -70 dBFS */
  struct Ch {
    double e = 0.0, p = 0.0, de = 0.0, dp = 0.0;     /* this frame: energy, product with channel 0; d: of the differences */
    double se = 0.0, sp = 0.0, sde = 0.0, sdp = 0.0; /* over the last 0.2 s */
    float last = 0.f;
    float from = 1.f, gain = 1.f;
  };
  void EndFrame() {
    pos_ = 0;
    for (auto& c : ch_) {
      c.se = c.se * kKeep + c.e;
      c.sp = c.sp * kKeep + c.p;
      c.sde = c.sde * kKeep + c.de;
      c.sdp = c.sdp * kKeep + c.dp;
      c.e = c.p = c.de = c.dp = 0.0;
      c.from = c.gain;
    }
    const double s0 = ch_[0].se, d0 = ch_[0].sde;
    if (s0 < kFloor) return;
    for (size_t k = 1; k < ch_.size(); ++k) {
      Ch& c = ch_[k];
      if (c.se < kFloor) continue;
      const double q = c.sp * c.sp, all = s0 * c.se; /* the correlation's square */
      if (c.sp < 0.0 && q > 0.64 * all && c.sdp < 0.0 && c.sdp * c.sdp > 0.36 * d0 * c.sde) c.gain = -1.f;
      else if (c.sp > 0.0 && q > 0.25 * all) c.gain = 1.f;
    }
  }
  std::vector<Ch> ch_;
  int32_t pos_ = 0;
};

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_MIX_POLARITY_HPP_ */

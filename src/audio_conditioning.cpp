/**
 * @file audio_conditioning.cpp
 * @brief Light adaptive input conditioning (audio_conditioning.hpp).
 */
#include "sherpa_embed_asr/audio_conditioning.hpp"

#include <algorithm>
#include <cmath>

namespace sherpa_embed_asr {
namespace {
constexpr double kSr = 16000.0;
constexpr double kPi = 3.14159265358979323846;

/* mean-square amplitude of the f component of x[0..n) (a sine A -> A^2 / 2) */
double GoertzelPower(const double* x, int n, double f) {
  const double w = 2 * kPi * f / kSr;
  const double coeff = 2 * std::cos(w);
  double s1 = 0, s2 = 0;
  for (int i = 0; i < n; ++i) {
    const double s0 = x[i] + coeff * s1 - s2;
    s2 = s1;
    s1 = s0;
  }
  const double p = s1 * s1 + s2 * s2 - coeff * s1 * s2;
  return 2 * p / (static_cast<double>(n) * n);
}
}  // namespace

AudioConditioner::Biquad AudioConditioner::HighPass(double fc) {
  const double w0 = 2 * kPi * fc / kSr, c = std::cos(w0), s = std::sin(w0);
  const double alpha = s / (2 / std::sqrt(2.0)), a0 = 1 + alpha;
  Biquad b;
  b.b0 = (1 + c) / 2 / a0;
  b.b1 = -(1 + c) / a0;
  b.b2 = (1 + c) / 2 / a0;
  b.a1 = -2 * c / a0;
  b.a2 = (1 - alpha) / a0;
  return b;
}

AudioConditioner::Biquad AudioConditioner::Notch(double f0, double q) {
  const double w0 = 2 * kPi * f0 / kSr, c = std::cos(w0), s = std::sin(w0);
  const double alpha = s / (2 * q), a0 = 1 + alpha;
  Biquad b;
  b.b0 = 1 / a0;
  b.b1 = -2 * c / a0;
  b.b2 = 1 / a0;
  b.a1 = -2 * c / a0;
  b.a2 = (1 - alpha) / a0;
  return b;
}

void AudioConditioner::Init(const AudioConditioningParams& p) {
  p_ = p;
  enabled_ = true;
  Reset();
}

void AudioConditioner::Reset() {
  hpf_ = p_.hpf_hz > 0 ? HighPass(p_.hpf_hz) : Biquad{};
  vad_hpf_ = p_.vad_hpf_hz > 0 ? HighPass(p_.vad_hpf_hz) : Biquad{};
  notch_on_ = false;
  st_ = AudioConditioningStats{};
  gain_on_ = false;
  gain_lin_ = 1.0;
  peak_db_ = -90.0;
  speech_e_ = 1e-9;
  hum_seen_[0] = hum_seen_[1] = 0.0;
  hum_gone_ = 0.0;
  fill_ = 0;
  win_pos_ = win_fill_ = 0;
}

void AudioConditioner::Process(float* x, size_t n) {
  if (!enabled_) return;
  frame_log_.clear();
  for (size_t i = 0; i < n; ++i) {
    const double raw = x[i];
    const double hp = p_.hpf_hz > 0 ? hpf_.Run(raw) : raw;
    double y = hp;
    if (notch_on_)
      for (Biquad& b : notch_) y = b.Run(y);
    y *= gain_lin_;
    x[i] = static_cast<float>(std::max(-1.0, std::min(1.0, y)));
    raw_[fill_] = raw;
    hp_[fill_] = hp;
    if (++fill_ == kBlock) {
      call_i_ = i;
      Analyse();
      fill_ = 0;
    }
  }
}

void AudioConditioner::ProcessSplit(const float* in, float* asr, float* vad, size_t n) {
  if (!enabled_) {
    std::copy(in, in + n, asr);
    std::copy(in, in + n, vad);
    return;
  }
  frame_log_.clear();
  for (size_t i = 0; i < n; ++i) {
    const double raw = in[i];
    const double hp = p_.hpf_hz > 0 ? hpf_.Run(raw) : raw;
    double y = hp;
    if (notch_on_)
      for (Biquad& b : notch_) y = b.Run(y);
    asr[i] = p_.asr_filter ? static_cast<float>(std::max(-1.0, std::min(1.0, y))) : in[i];
    double v = p_.vad_hpf_hz > 0 ? vad_hpf_.Run(y) : y;
    v *= gain_lin_;
    vad[i] = static_cast<float>(std::max(-1.0, std::min(1.0, v)));
    raw_[fill_] = raw;
    hp_[fill_] = hp;
    if (++fill_ == kBlock) {
      call_i_ = i;
      Analyse();
      fill_ = 0;
    }
  }
}

void AudioConditioner::Analyse() {
  ++st_.frames;
  double e = 0.0;
  for (int i = 0; i < kBlock; ++i) {
    if (std::fabs(raw_[i]) >= 0.999) ++st_.clipped;
    e += hp_[i] * hp_[i];
    win_[win_pos_] = hp_[i];
    win_pos_ = (win_pos_ + 1) % kHumWin;
  }
  win_fill_ = std::min(kHumWin, win_fill_ + kBlock);
  e = e / kBlock + 1e-12;
  const double db = 10 * std::log10(e);
  if (log_frames_) frame_log_.emplace_back(call_i_, static_cast<float>(db));
  st_.noise_dbfs = (st_.frames == 1 || db < st_.noise_dbfs) ? db : st_.noise_dbfs + 0.005;
  peak_db_ = db > peak_db_ ? db : peak_db_ - 0.02;
  const bool speech = db > st_.noise_dbfs + 12.0 && db > peak_db_ - 25.0 && db > -75.0;
  if (speech) {
    ++st_.speech_frames;
    speech_e_ = st_.speech_frames == 1 ? e : 0.98 * speech_e_ + 0.02 * e;
    st_.speech_dbfs = 10 * std::log10(speech_e_);
  }
  if (!speech && win_fill_ == kHumWin) Hum();
  if (p_.gain && speech && st_.speech_frames >= 100) {
    if (st_.speech_dbfs < p_.gain_below_dbfs) gain_on_ = true;
    else if (st_.speech_dbfs > p_.gain_release_dbfs) gain_on_ = false;
    const double want = gain_on_ ? std::min(p_.max_gain_db, std::max(0.0, p_.target_dbfs - st_.speech_dbfs)) : 0.0;
    st_.gain_db += std::max(-0.1, std::min(0.1, want - st_.gain_db));
    gain_lin_ = std::pow(10.0, st_.gain_db / 20);
  }
}

void AudioConditioner::Hum() {
  /* the window in time order (the ring starts at win_pos_) */
  double w[kHumWin];
  double total = 0.0;
  for (int i = 0; i < kHumWin; ++i) {
    w[i] = win_[(win_pos_ + i) % kHumWin];
    total += w[i] * w[i];
  }
  total = total / kHumWin + 1e-12;
  const double fs[2] = {50.0, 60.0};
  int best = -1;
  double best_h = 0.0;
  for (int k = 0; k < 2; ++k) {
    double h = 0.0;
    for (int m = 1; m <= 3; ++m) h += GoertzelPower(w, kHumWin, fs[k] * m);
    if (h > best_h) {
      best_h = h;
      best = k;
    }
  }
  const bool hum = best >= 0 && best_h / total >= p_.hum_ratio && 10 * std::log10(best_h + 1e-12) >= p_.hum_min_dbfs;
  for (int k = 0; k < 2; ++k)
    hum_seen_[k] = (hum && k == best) ? hum_seen_[k] + 0.01 : std::max(0.0, hum_seen_[k] - 0.01);
  if (st_.hum_hz == 0.0) {
    for (int k = 0; k < 2; ++k) {
      if (hum_seen_[k] >= p_.hum_on_sec) {
        st_.hum_hz = fs[k];
        hum_gone_ = 0.0;
        if (p_.notch) {
          for (int m = 0; m < 3; ++m) notch_[m] = Notch(fs[k] * (m + 1), p_.notch_q);
          notch_on_ = true;
        }
        break;
      }
    }
  } else {
    hum_gone_ = (hum && fs[best] == st_.hum_hz) ? 0.0 : hum_gone_ + 0.01;
    if (hum_gone_ >= p_.hum_off_sec) {
      st_.hum_hz = 0.0;
      hum_gone_ = 0.0;
      notch_on_ = false;
    }
  }
}

}  // namespace sherpa_embed_asr

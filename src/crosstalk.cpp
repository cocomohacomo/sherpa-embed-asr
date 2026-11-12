/**
 * @file crosstalk.cpp
 * @brief Subband NLMS cross-talk canceller (see crosstalk.hpp).
 */
#include "crosstalk.hpp"

#include <algorithm>
#include <cmath>

namespace sherpa_embed_asr {

void Fft(std::vector<std::complex<float>>& a, bool inverse) {
  const size_t n = a.size();
  for (size_t i = 1, j = 0; i < n; ++i) {
    size_t bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) std::swap(a[i], a[j]);
  }
  for (size_t len = 2; len <= n; len <<= 1) {
    const double ang = 2.0 * 3.14159265358979323846 / static_cast<double>(len) * (inverse ? 1.0 : -1.0);
    const std::complex<float> wl(static_cast<float>(std::cos(ang)), static_cast<float>(std::sin(ang)));
    for (size_t i = 0; i < n; i += len) {
      std::complex<float> w(1.f, 0.f);
      for (size_t k = 0; k < len / 2; ++k) {
        const std::complex<float> u = a[i + k];
        const std::complex<float> v = a[i + k + len / 2] * w;
        a[i + k] = u + v;
        a[i + k + len / 2] = u - v;
        w *= wl;
      }
    }
  }
}

void OwnVoiceDetector::Init(int32_t channels, int32_t env_frames, int32_t frames_per_sec) {
  C_ = channels;
  env_ = std::max(1, env_frames);
  fps_ = std::max(1, frames_per_sec);
  frames_ = 0;
  const size_t C = static_cast<size_t>(std::max(0, C_));
  recent_.assign(C, std::vector<float>(static_cast<size_t>(env_), -120.f));
  recent_max_.assign(C, -120.f);
  floor_hist_.assign(C, {});
  floor_.assign(C, 0.f);
  leak_.assign(C, std::vector<float>(C, -9.f)); /* before learning: about a fixed 3 dB window */
  leak_samples_.assign(C, std::vector<std::vector<float>>(C));
  leak_pos_.assign(C, std::vector<size_t>(C, 0));
}

void OwnVoiceDetector::Update(const float* db, float margin_db, uint8_t* own, uint8_t* explained) {
  const size_t C = static_cast<size_t>(C_);
  const size_t floor_len = static_cast<size_t>(fps_) * 10;
  for (size_t k = 0; k < C; ++k) {
    recent_[k][static_cast<size_t>(frames_ % env_)] = db[k];
    recent_max_[k] = *std::max_element(recent_[k].begin(), recent_[k].end());
    auto& fh = floor_hist_[k];
    if (fh.size() < floor_len) fh.push_back(db[k]);
    else fh[static_cast<size_t>(frames_ % static_cast<int64_t>(floor_len))] = db[k];
    if (frames_ % 25 == 0 || fh.size() < 25) {
      std::vector<float> v = fh;
      std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 10), v.end());
      floor_[k] = v[v.size() / 10];
    }
  }
  /* leak learning: the loudest channel, clearly speaking -> what the others hear of it */
  constexpr size_t kLeakHist = 2000;
  size_t top = 0;
  for (size_t k = 1; k < C; ++k)
    if (db[k] > db[top]) top = k;
  if (db[top] > floor_[top] + 25.f) {
    for (size_t k = 0; k < C; ++k) {
      if (k == top) continue;
      auto& v = leak_samples_[k][top];
      const float d = std::min(0.f, db[k] - db[top]);
      if (v.size() < kLeakHist) {
        v.push_back(d);
      } else {
        v[leak_pos_[k][top]] = d;
        leak_pos_[k][top] = (leak_pos_[k][top] + 1) % kLeakHist;
      }
      if (v.size() >= 100 && v.size() % 20 == 0) {
        std::vector<float> m = v;
        const size_t q = m.size() / 5;
        std::nth_element(m.begin(), m.begin() + static_cast<std::ptrdiff_t>(q), m.end());
        leak_[k][top] = std::max(-40.f, m[q]);
      }
    }
  }
  for (size_t k = 0; k < C; ++k) {
    float expect = -120.f; /* the others' voices as heard in channel k */
    for (size_t j = 0; j < C; ++j)
      if (j != k) expect = std::max(expect, recent_max_[j] + leak_[k][j]);
    own[k] = (db[k] >= expect + margin_db && db[k] > floor_[k] + 15.f) ? 1 : 0;
    if (explained) explained[k] = db[k] <= expect + 3.f ? 1 : 0;
  }
  ++frames_;
}

void CrosstalkCanceller::Init(int32_t channels, int32_t taps, float mu, float margin_db) {
  C_ = channels;
  taps_ = std::max(1, taps);
  mu_ = mu;
  delta_ = margin_db;
  win_.resize(kN);
  for (int32_t i = 0; i < kN; ++i)
    win_[static_cast<size_t>(i)] =
        static_cast<float>(std::sqrt(0.5 - 0.5 * std::cos(2.0 * 3.14159265358979323846 * i / kN)));
  Clear();
}

void CrosstalkCanceller::Clear() {
  const size_t C = static_cast<size_t>(std::max(0, C_));
  in_buf_.assign(C, std::vector<float>(kN, 0.f));
  pending_.assign(C, {});
  ola_.assign(C, std::vector<float>(kN, 0.f));
  hist_.assign(C, std::vector<std::vector<std::complex<float>>>(static_cast<size_t>(taps_),
                                                                 std::vector<std::complex<float>>(kBins)));
  hist_pos_ = 0;
  w_.assign(C, std::vector<std::vector<std::vector<std::complex<float>>>>(
                   C > 0 ? C - 1 : 0, std::vector<std::vector<std::complex<float>>>(
                                          static_cast<size_t>(taps_), std::vector<std::complex<float>>(kBins))));
  own_.Init(C_, kEnv, 16000 / kHop);
  hops_ = 0;
  skip_ = kN - kHop;
  fft_.assign(kN, {});
}

void CrosstalkCanceller::Push(const float* const* in, int32_t n, std::vector<std::vector<float>>* out) {
  for (int32_t c = 0; c < C_; ++c) pending_[static_cast<size_t>(c)].insert(pending_[static_cast<size_t>(c)].end(), in[c], in[c] + n);
  while (static_cast<int32_t>(pending_[0].size()) >= kHop) Frame(out);
}

void CrosstalkCanceller::Flush(std::vector<std::vector<float>>* out) {
  if (C_ <= 0) return;
  /* still owed: the pending input + what the STFT holds back */
  const int32_t p = static_cast<int32_t>(pending_[0].size());
  const int32_t owed = p + (kN - kHop) - skip_;
  const int32_t need = owed + (kHop - owed % kHop) % kHop + skip_ - p; /* zeros to complete the frames */
  std::vector<size_t> before(static_cast<size_t>(C_));
  for (int32_t c = 0; c < C_; ++c) {
    before[static_cast<size_t>(c)] = (*out)[static_cast<size_t>(c)].size();
    pending_[static_cast<size_t>(c)].insert(pending_[static_cast<size_t>(c)].end(), static_cast<size_t>(std::max(0, need)), 0.f);
  }
  while (static_cast<int32_t>(pending_[0].size()) >= kHop) Frame(out);
  for (int32_t c = 0; c < C_; ++c) {
    auto& o = (*out)[static_cast<size_t>(c)];
    const size_t keep = before[static_cast<size_t>(c)] + static_cast<size_t>(std::max(0, owed));
    if (o.size() > keep) o.resize(keep);
  }
  /* the filters stay (same microphones in the next stream); the signal state restarts */
  const auto w = w_;
  Clear();
  w_ = w;
}

void CrosstalkCanceller::Frame(std::vector<std::vector<float>>* out) {
  const size_t C = static_cast<size_t>(C_);
  /* raw levels of this hop (adaptation guard) */
  std::vector<float> db(C);
  for (size_t c = 0; c < C; ++c) {
    auto& buf = in_buf_[c];
    std::move(buf.begin() + kHop, buf.end(), buf.begin());
    std::copy(pending_[c].begin(), pending_[c].begin() + kHop, buf.end() - kHop);
    pending_[c].erase(pending_[c].begin(), pending_[c].begin() + kHop);
    double e = 0.0;
    for (int32_t i = kN - kHop; i < kN; ++i) e += static_cast<double>(buf[static_cast<size_t>(i)]) * buf[static_cast<size_t>(i)];
    db[c] = static_cast<float>(10.0 * std::log10(e / kHop + 1e-12));
  }
  std::vector<uint8_t> own(C), explained(C);
  own_.Update(db.data(), delta_, own.data(), explained.data());
  /* analysis */
  hist_pos_ = (hist_pos_ + 1) % taps_;
  for (size_t c = 0; c < C; ++c) {
    for (int32_t i = 0; i < kN; ++i) fft_[static_cast<size_t>(i)] = {in_buf_[c][static_cast<size_t>(i)] * win_[static_cast<size_t>(i)], 0.f};
    Fft(fft_, false);
    std::copy(fft_.begin(), fft_.begin() + kBins, hist_[c][static_cast<size_t>(hist_pos_)].begin());
  }
  std::vector<std::complex<float>> e(kBins);
  for (size_t j = 0; j < C; ++j) {
    const auto& xj = hist_[j][static_cast<size_t>(hist_pos_)];
    std::copy(xj.begin(), xj.end(), e.begin());
    size_t r = 0;
    for (size_t k = 0; k < C; ++k) {
      if (k == j) continue;
      for (int32_t l = 0; l < taps_; ++l) {
        const auto& xk = hist_[k][static_cast<size_t>((hist_pos_ - l + taps_) % taps_)];
        const auto& w = w_[j][r][static_cast<size_t>(l)];
        for (int32_t b = 0; b < kBins; ++b) e[static_cast<size_t>(b)] -= w[static_cast<size_t>(b)] * xk[static_cast<size_t>(b)];
      }
      ++r;
    }
    if (!own[j] && explained[j]) { /* nothing of channel j's own speaker in it */
      r = 0;
      for (size_t k = 0; k < C; ++k) {
        if (k == j) continue;
        if (own[k]) {
          std::vector<float> p(kBins, 1e-8f);
          for (int32_t l = 0; l < taps_; ++l) {
            const auto& xk = hist_[k][static_cast<size_t>((hist_pos_ - l + taps_) % taps_)];
            for (int32_t b = 0; b < kBins; ++b) p[static_cast<size_t>(b)] += std::norm(xk[static_cast<size_t>(b)]);
          }
          for (int32_t l = 0; l < taps_; ++l) {
            const auto& xk = hist_[k][static_cast<size_t>((hist_pos_ - l + taps_) % taps_)];
            auto& w = w_[j][r][static_cast<size_t>(l)];
            for (int32_t b = 0; b < kBins; ++b)
              w[static_cast<size_t>(b)] += mu_ * std::conj(xk[static_cast<size_t>(b)]) * e[static_cast<size_t>(b)] / p[static_cast<size_t>(b)];
          }
        }
        ++r;
      }
    }
    /* synthesis: real spectrum back to the time domain, overlap-add */
    for (int32_t b = 0; b < kBins; ++b) fft_[static_cast<size_t>(b)] = e[static_cast<size_t>(b)];
    for (int32_t b = kBins; b < kN; ++b) fft_[static_cast<size_t>(b)] = std::conj(e[static_cast<size_t>(kN - b)]);
    Fft(fft_, true);
    auto& ola = ola_[j];
    const float scale = static_cast<float>(kHop) / (0.5f * kN) / kN; /* sqrt-Hann^2 sums to N/(2 hop); ifft 1/N */
    for (int32_t i = 0; i < kN; ++i) ola[static_cast<size_t>(i)] += fft_[static_cast<size_t>(i)].real() * win_[static_cast<size_t>(i)] * scale;
    /* the first hop is complete */
    auto& o = (*out)[j];
    const int32_t drop = std::min(skip_, kHop);
    o.insert(o.end(), ola.begin() + drop, ola.begin() + kHop);
    std::move(ola.begin() + kHop, ola.end(), ola.begin());
    std::fill(ola.end() - kHop, ola.end(), 0.f);
  }
  skip_ = std::max(0, skip_ - kHop);
  ++hops_;
}

}  // namespace sherpa_embed_asr

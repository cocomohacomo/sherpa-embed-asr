/**
 * @file crosstalk.cpp
 * @brief Subband NLMS cross-talk canceller (see crosstalk.hpp).
 */
#include "crosstalk.hpp"

#include "cpu_features.hpp"

#include <algorithm>
#include <cmath>

#if defined(__x86_64__) || defined(_M_X64)
#define SEA_X64 1
#include <immintrin.h>
/* avx2 without fma: the same roundings as the portable loops */
#if defined(_MSC_VER)
#define SEA_AVX2
#else
#define SEA_AVX2 __attribute__((target("avx2")))
#endif
#endif

namespace sherpa_embed_asr {

namespace {
/* The canceller's loops over the bins of one tap; the AVX2 versions give the
 * same bits as the portable ones (checked by the unit tests). */
/* p += |x|^2 */
void AddPowerPortable(const float* xr, const float* xi, float* p, size_t n, size_t b = 0) {
  for (; b < n; ++b) p[b] += xr[b] * xr[b] + xi[b] * xi[b];
}
/* e -= w x */
void SubFilteredPortable(const float* wr, const float* wi, const float* xr, const float* xi, float* er, float* ei,
                         size_t n, size_t b = 0) {
  for (; b < n; ++b) {
    er[b] -= wr[b] * xr[b] - wi[b] * xi[b];
    ei[b] -= wr[b] * xi[b] + wi[b] * xr[b];
  }
}
/* w += g conj(x) e */
void AdaptPortable(const float* g, const float* xr, const float* xi, const float* er, const float* ei, float* wr,
                   float* wi, size_t n, size_t b = 0) {
  for (; b < n; ++b) {
    wr[b] += g[b] * (xr[b] * er[b] + xi[b] * ei[b]);
    wi[b] += g[b] * (xr[b] * ei[b] - xi[b] * er[b]);
  }
}

#if defined(SEA_X64)
SEA_AVX2 void AddPowerAvx2(const float* xr, const float* xi, float* p, size_t n) {
  size_t b = 0;
  for (; b + 8 <= n; b += 8) {
    const __m256 r = _mm256_loadu_ps(xr + b), i = _mm256_loadu_ps(xi + b);
    _mm256_storeu_ps(p + b, _mm256_add_ps(_mm256_loadu_ps(p + b), _mm256_add_ps(_mm256_mul_ps(r, r), _mm256_mul_ps(i, i))));
  }
  AddPowerPortable(xr, xi, p, n, b);
}
SEA_AVX2 void SubFilteredAvx2(const float* wr, const float* wi, const float* xr, const float* xi, float* er, float* ei,
                              size_t n) {
  size_t b = 0;
  for (; b + 8 <= n; b += 8) {
    const __m256 a = _mm256_loadu_ps(wr + b), c = _mm256_loadu_ps(wi + b);
    const __m256 r = _mm256_loadu_ps(xr + b), i = _mm256_loadu_ps(xi + b);
    _mm256_storeu_ps(er + b, _mm256_sub_ps(_mm256_loadu_ps(er + b), _mm256_sub_ps(_mm256_mul_ps(a, r), _mm256_mul_ps(c, i))));
    _mm256_storeu_ps(ei + b, _mm256_sub_ps(_mm256_loadu_ps(ei + b), _mm256_add_ps(_mm256_mul_ps(a, i), _mm256_mul_ps(c, r))));
  }
  SubFilteredPortable(wr, wi, xr, xi, er, ei, n, b);
}
SEA_AVX2 void AdaptAvx2(const float* g, const float* xr, const float* xi, const float* er, const float* ei, float* wr,
                        float* wi, size_t n) {
  size_t b = 0;
  for (; b + 8 <= n; b += 8) {
    const __m256 r = _mm256_loadu_ps(xr + b), i = _mm256_loadu_ps(xi + b), m = _mm256_loadu_ps(g + b);
    const __m256 u = _mm256_loadu_ps(er + b), v = _mm256_loadu_ps(ei + b);
    _mm256_storeu_ps(wr + b, _mm256_add_ps(_mm256_loadu_ps(wr + b),
                                           _mm256_mul_ps(m, _mm256_add_ps(_mm256_mul_ps(r, u), _mm256_mul_ps(i, v)))));
    _mm256_storeu_ps(wi + b, _mm256_add_ps(_mm256_loadu_ps(wi + b),
                                           _mm256_mul_ps(m, _mm256_sub_ps(_mm256_mul_ps(r, v), _mm256_mul_ps(i, u)))));
  }
  AdaptPortable(g, xr, xi, er, ei, wr, wi, n, b);
}
#endif

/* bit-reversal order and twiddles exp(-2 pi i k / n), k < n/2, per size
 * (the canceller 512, AuxIVA 2048, the auto analysis 512), per thread */
struct FftPlan {
  size_t n = 0;
  std::vector<uint32_t> rev;
  std::vector<std::complex<float>> tw;
};
const FftPlan& Plan(size_t n) {
  thread_local std::vector<FftPlan> plans;
  for (const auto& p : plans)
    if (p.n == n) return p;
  FftPlan p;
  p.n = n;
  p.rev.resize(n);
  for (size_t i = 1, j = 0; i < n; ++i) {
    size_t bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    p.rev[i] = static_cast<uint32_t>(j);
  }
  p.tw.resize(n / 2);
  for (size_t k = 0; k < n / 2; ++k) {
    const double ang = -2.0 * 3.14159265358979323846 * static_cast<double>(k) / static_cast<double>(n);
    p.tw[k] = {static_cast<float>(std::cos(ang)), static_cast<float>(std::sin(ang))};
  }
  plans.push_back(std::move(p));
  return plans.back();
}
}  // namespace

void Fft(std::vector<std::complex<float>>& a, bool inverse) {
  const size_t n = a.size();
  if (n < 2) return;
  const FftPlan& p = Plan(n);
  for (size_t i = 1; i < n; ++i)
    if (i < p.rev[i]) std::swap(a[i], a[p.rev[i]]);
  for (size_t len = 2; len <= n; len <<= 1) {
    const size_t half = len / 2, step = n / len;
    for (size_t i = 0; i < n; i += len) {
      for (size_t k = 0; k < half; ++k) {
        const std::complex<float> t = p.tw[k * step];
        const float wr = t.real(), wi = inverse ? -t.imag() : t.imag();
        const std::complex<float> u = a[i + k];
        const std::complex<float> x = a[i + k + half];
        const std::complex<float> v(x.real() * wr - x.imag() * wi, x.real() * wi + x.imag() * wr);
        a[i + k] = u + v;
        a[i + k + half] = u - v;
      }
    }
  }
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

void CrosstalkCanceller::Clear(bool preserve_filters) {
  const size_t C = static_cast<size_t>(std::max(0, C_));
  in_buf_.assign(C, std::vector<float>(kN, 0.f));
  pending_.assign(C, {});
  ola_.assign(C, std::vector<float>(kN, 0.f));
  const size_t T = static_cast<size_t>(taps_), B = static_cast<size_t>(kBins);
  hre_.assign(C * T * B, 0.f);
  him_.assign(C * T * B, 0.f);
  hist_pos_ = 0;
  const size_t R = C > 0 ? C - 1 : 0;
  if (!preserve_filters) {
    wre_.assign(C * R * T * B, 0.f);
    wim_.assign(C * R * T * B, 0.f);
  }
  pow_.assign(C * B, 0.f);
  step_.assign(B, 0.f);
  ere_.assign(B, 0.f);
  eim_.assign(B, 0.f);
  db_.assign(C, 0.f);
  own_flag_.assign(C, 0);
  explained_.assign(C, 0);
  quiet_.assign(C, 0);
  own_.Init(C_, kEnv, 16000 / kHop);
  hops_ = 0;
  skip_ = kN - kHop;
}

void CrosstalkCanceller::Push(const float* const* in, int32_t n, std::vector<std::vector<float>>* out) {
  for (int32_t c = 0; c < C_; ++c) pending_[static_cast<size_t>(c)].insert(pending_[static_cast<size_t>(c)].end(), in[c], in[c] + n);
  Drain(out);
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
  Drain(out);
  for (int32_t c = 0; c < C_; ++c) {
    auto& o = (*out)[static_cast<size_t>(c)];
    const size_t keep = before[static_cast<size_t>(c)] + static_cast<size_t>(std::max(0, owed));
    if (o.size() > keep) o.resize(keep);
  }
  /* Keep adaptive filters in place while resetting only signal state.
   * Copying W here doubled its potentially large C*(C-1)*taps*bins footprint. */
  Clear(true);
}

void CrosstalkCanceller::Drain(std::vector<std::vector<float>>* out) {
  /* consume whole hops by offset, then drop them at once (see OnlineAuxIva) */
  head_ = 0;
  while (pending_[0].size() - head_ >= static_cast<size_t>(kHop)) {
    Frame(out);
    head_ += static_cast<size_t>(kHop);
  }
  for (auto& p : pending_) p.erase(p.begin(), p.begin() + static_cast<std::ptrdiff_t>(head_));
  head_ = 0;
}

void CrosstalkCanceller::Frame(std::vector<std::vector<float>>* out) {
  const size_t C = static_cast<size_t>(C_);
  const size_t T = static_cast<size_t>(taps_), B = static_cast<size_t>(kBins);
#if defined(SEA_X64)
  const bool avx2 = CpuHasAvx2() && !portable_;
#endif
  /* raw levels of this hop (adaptation guard) */
  for (size_t c = 0; c < C; ++c) {
    auto& buf = in_buf_[c];
    std::move(buf.begin() + kHop, buf.end(), buf.begin());
    std::copy(pending_[c].begin() + static_cast<std::ptrdiff_t>(head_),
              pending_[c].begin() + static_cast<std::ptrdiff_t>(head_ + static_cast<size_t>(kHop)), buf.end() - kHop);
    double e = 0.0;
    for (int32_t i = kN - kHop; i < kN; ++i) e += static_cast<double>(buf[static_cast<size_t>(i)]) * buf[static_cast<size_t>(i)];
    db_[c] = static_cast<float>(10.0 * std::log10(e / kHop + 1e-12));
  }
  own_.Update(db_.data(), delta_, own_flag_.data(), explained_.data(), quiet_.data());
  /* analysis */
  hist_pos_ = (hist_pos_ + 1) % taps_;
  for (size_t c = 0; c < C; ++c) {
    for (int32_t i = 0; i < kN; ++i) tbuf_[static_cast<size_t>(i)] = in_buf_[c][static_cast<size_t>(i)] * win_[static_cast<size_t>(i)];
    rfft_.Forward(tbuf_.data(), spec_.data());
    float* hr = &hre_[(c * T + static_cast<size_t>(hist_pos_)) * B];
    float* hi = &him_[(c * T + static_cast<size_t>(hist_pos_)) * B];
    for (size_t b = 0; b < B; ++b) {
      hr[b] = spec_[b].real();
      hi[b] = spec_[b].imag();
    }
  }
  /* each reference's power over the taps, once per hop (the NLMS step size) */
  bool any_learn = false;
  for (size_t j = 0; j < C; ++j) any_learn = any_learn || (!own_flag_[j] && explained_[j]);
  if (any_learn) {
    for (size_t k = 0; k < C; ++k) {
      if (!own_flag_[k]) continue;
      float* p = &pow_[k * B];
      std::fill(p, p + B, 1e-8f);
      for (size_t l = 0; l < T; ++l) {
        const float* hr = &hre_[(k * T + l) * B];
        const float* hi = &him_[(k * T + l) * B];
#if defined(SEA_X64)
        if (avx2) {
          AddPowerAvx2(hr, hi, p, B);
          continue;
        }
#endif
        AddPowerPortable(hr, hi, p, B);
      }
    }
  }
  float* er = ere_.data();
  float* ei = eim_.data();
  for (size_t j = 0; j < C; ++j) {
    std::copy_n(&hre_[(j * T + static_cast<size_t>(hist_pos_)) * B], B, er);
    std::copy_n(&him_[(j * T + static_cast<size_t>(hist_pos_)) * B], B, ei);
    /* A quiet target is copied straight through below. Do not calculate
     * the C-1 adaptive filters only to throw their result away: for a
     * microphone-per-speaker array this is the dominant O(C^2 * taps * bins)
     * part of Frame(). Keeping the input spectrum in er/ei is bit-identical
     * to the previous post-loop copy. */
    if (!quiet_[j]) {
      size_t r = 0;
      for (size_t k = 0; k < C; ++k) {
        if (k == j) continue;
        for (size_t l = 0; l < T; ++l) {
          const size_t tap = (static_cast<size_t>(hist_pos_) + T - l) % T;
          const float* xr = &hre_[(k * T + tap) * B];
          const float* xi = &him_[(k * T + tap) * B];
          const float* wr = &wre_[(((j * (C - 1)) + r) * T + l) * B];
          const float* wi = &wim_[(((j * (C - 1)) + r) * T + l) * B];
#if defined(SEA_X64)
          if (avx2) {
            SubFilteredAvx2(wr, wi, xr, xi, er, ei, B);
            continue;
          }
#endif
          SubFilteredPortable(wr, wi, xr, xi, er, ei, B);
        }
        ++r;
      }
    }
    if (!own_flag_[j] && explained_[j]) { /* nothing of channel j's own speaker in it */
      size_t r = 0;
      for (size_t k = 0; k < C; ++k) {
        if (k == j) continue;
        if (own_flag_[k]) {
          float* g = step_.data(); /* mu / p: the same for every tap */
          for (size_t b = 0; b < B; ++b) g[b] = mu_ / pow_[k * B + b];
          for (size_t l = 0; l < T; ++l) {
            const size_t tap = (static_cast<size_t>(hist_pos_) + T - l) % T;
            const float* xr = &hre_[(k * T + tap) * B];
            const float* xi = &him_[(k * T + tap) * B];
            float* wr = &wre_[(((j * (C - 1)) + r) * T + l) * B];
            float* wi = &wim_[(((j * (C - 1)) + r) * T + l) * B];
#if defined(SEA_X64)
            if (avx2) {
              AdaptAvx2(g, xr, xi, er, ei, wr, wi, B);
              continue;
            }
#endif
            AdaptPortable(g, xr, xi, er, ei, wr, wi, B);
          }
        }
        ++r;
      }
    }
    /* nothing of the others arrives in a quiet channel, so there is nothing to
     * take out: what an earlier overlap left in the filter would put their
     * voices in (it learns nothing here and cannot forget it) */
    if (quiet_[j]) {
      std::copy_n(&hre_[(j * T + static_cast<size_t>(hist_pos_)) * B], B, er);
      std::copy_n(&him_[(j * T + static_cast<size_t>(hist_pos_)) * B], B, ei);
    }
    /* synthesis: real spectrum back to the time domain, overlap-add */
    for (size_t b = 0; b < B; ++b) spec_[b] = {er[b], ei[b]};
    rfft_.Inverse(spec_.data(), tbuf_.data());
    auto& ola = ola_[j];
    const float scale = static_cast<float>(kHop) / (0.5f * kN) / kN; /* sqrt-Hann^2 sums to N/(2 hop); ifft 1/N */
    for (int32_t i = 0; i < kN; ++i) ola[static_cast<size_t>(i)] += tbuf_[static_cast<size_t>(i)] * win_[static_cast<size_t>(i)] * scale;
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

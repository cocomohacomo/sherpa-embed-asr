/**
 * @file fft.cpp
 * @brief FftSplit / RealFft (see fft.hpp).
 */
#include "fft.hpp"

#include <cmath>

namespace sherpa_embed_asr {
namespace {

struct Plan {
  size_t m = 0;
  std::vector<uint32_t> rev;
  /* twiddles of every stage, one after the other: stage with half-length h
   * holds exp(-2 pi i k / (2h)), k < h, starting at offset h - 1 */
  std::vector<float> tr, ti;
};

const Plan& GetPlan(size_t m) {
  thread_local std::vector<Plan> plans;
  for (const auto& p : plans)
    if (p.m == m) return p;
  Plan p;
  p.m = m;
  p.rev.assign(m, 0);
  for (size_t i = 1, j = 0; i < m; ++i) {
    size_t bit = m >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    p.rev[i] = static_cast<uint32_t>(j);
  }
  p.tr.assign(m > 0 ? m - 1 : 0, 0.f);
  p.ti.assign(m > 0 ? m - 1 : 0, 0.f);
  for (size_t h = 1; h < m; h <<= 1)
    for (size_t k = 0; k < h; ++k) {
      const double a = -3.14159265358979323846 * static_cast<double>(k) / static_cast<double>(h);
      p.tr[h - 1 + k] = static_cast<float>(std::cos(a));
      p.ti[h - 1 + k] = static_cast<float>(std::sin(a));
    }
  plans.push_back(std::move(p));
  return plans.back();
}

}  // namespace

void FftSplit(float* re, float* im, size_t m, bool inverse) {
  if (m < 2) return;
  const Plan& p = GetPlan(m);
  for (size_t i = 1; i < m; ++i) {
    const size_t j = p.rev[i];
    if (i < j) {
      std::swap(re[i], re[j]);
      std::swap(im[i], im[j]);
    }
  }
  const float sgn = inverse ? -1.f : 1.f;
  for (size_t h = 1; h < m; h <<= 1) {
    const float* tr = &p.tr[h - 1];
    const float* ti = &p.ti[h - 1];
    for (size_t i = 0; i < m; i += 2 * h) {
      float* ar = re + i;
      float* ai = im + i;
      float* br = re + i + h;
      float* bi = im + i + h;
      for (size_t k = 0; k < h; ++k) {
        const float wr = tr[k], wi = sgn * ti[k];
        const float vr = br[k] * wr - bi[k] * wi;
        const float vi = br[k] * wi + bi[k] * wr;
        br[k] = ar[k] - vr;
        bi[k] = ai[k] - vi;
        ar[k] += vr;
        ai[k] += vi;
      }
    }
  }
}

void RealFft::Reset(size_t n) {
  n_ = n;
  m_ = n / 2;
  zr_.assign(m_, 0.f);
  zi_.assign(m_, 0.f);
  wr_.assign(m_ + 1, 0.f);
  wi_.assign(m_ + 1, 0.f);
  for (size_t k = 0; k <= m_; ++k) {
    const double a = -2.0 * 3.14159265358979323846 * static_cast<double>(k) / static_cast<double>(n_);
    wr_[k] = static_cast<float>(std::cos(a));
    wi_[k] = static_cast<float>(std::sin(a));
  }
}

void RealFft::Forward(const float* in, std::complex<float>* out) {
  /* z[j] = x[2j] + i x[2j+1]; Z = FFT_m(z); X[k] = E[k] + W^k O[k] with
   * E = (Z[k] + conj Z[m-k]) / 2, O = (Z[k] - conj Z[m-k]) / 2i */
  for (size_t j = 0; j < m_; ++j) {
    zr_[j] = in[2 * j];
    zi_[j] = in[2 * j + 1];
  }
  FftSplit(zr_.data(), zi_.data(), m_, false);
  for (size_t k = 0; k <= m_; ++k) {
    const size_t a = k % m_, b = (m_ - k) % m_;
    const float zr = zr_[a], zi = zi_[a], cr = zr_[b], ci = -zi_[b]; /* Z[k], conj Z[m-k] */
    const float er = 0.5f * (zr + cr), ei = 0.5f * (zi + ci);
    /* O = (Z - conjZ') / (2i) = ((zi - ci) - i (zr - cr)) / 2 */
    const float or_ = 0.5f * (zi - ci), oi = -0.5f * (zr - cr);
    out[k] = {er + wr_[k] * or_ - wi_[k] * oi, ei + wr_[k] * oi + wi_[k] * or_};
  }
}

void RealFft::Inverse(const std::complex<float>* in, float* out) {
  /* E = X[k] + conj X[m-k], O = (X[k] - conj X[m-k]) W^-k (times 2: the
   * unnormalized inverse of size m then gives n x); z = IFFT_m(E + iO) */
  /* a real signal's DC and Nyquist bins are real: their imaginary parts
   * (left by filtering in the frequency domain) are dropped, as taking the
   * real part of a full complex inverse does */
  auto bin = [&](size_t k) {
    return (k == 0 || k == m_) ? std::complex<float>(in[k].real(), 0.f) : in[k];
  };
  for (size_t k = 0; k < m_; ++k) {
    const std::complex<float> x = bin(k), c = std::conj(bin(m_ - k));
    const float er = x.real() + c.real(), ei = x.imag() + c.imag();
    const float dr = x.real() - c.real(), di = x.imag() - c.imag();
    /* O = d * conj(W^k) */
    const float or_ = dr * wr_[k] + di * wi_[k], oi = di * wr_[k] - dr * wi_[k];
    zr_[k] = er - oi; /* E + iO */
    zi_[k] = ei + or_;
  }
  FftSplit(zr_.data(), zi_.data(), m_, true);
  for (size_t j = 0; j < m_; ++j) {
    out[2 * j] = zr_[j];
    out[2 * j + 1] = zi_[j];
  }
}

}  // namespace sherpa_embed_asr

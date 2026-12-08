/**
 * @file aux_iva.cpp
 * @brief Online AuxIVA, two channels (see aux_iva.hpp).
 */
#include "aux_iva.hpp"

#include <algorithm>
#include <cmath>


namespace sherpa_embed_asr {

void OnlineAuxIva::Init(int32_t nfft, float forget, int32_t iters) {
  n_ = nfft;
  hop_ = nfft / 4;
  bins_ = nfft / 2 + 1;
  forget_ = forget;
  iters_ = std::max(1, iters);
  win_.resize(static_cast<size_t>(n_));
  double s = 0.0;
  for (int32_t i = 0; i < n_; ++i) {
    win_[static_cast<size_t>(i)] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * 3.14159265358979323846 * i / n_));
    s += static_cast<double>(win_[static_cast<size_t>(i)]) * win_[static_cast<size_t>(i)];
  }
  norm_ = static_cast<float>(s / hop_); /* analysis x synthesis Hann at hop n/4 sums to this */
  Clear();
}

void OnlineAuxIva::Clear() {
  for (int c = 0; c < 2; ++c) {
    buf_[c].assign(static_cast<size_t>(n_), 0.f);
    pending_[c].clear();
    ola_[c].assign(static_cast<size_t>(n_), 0.f);
    x_[c].assign(static_cast<size_t>(bins_), {});
  }
  w_.assign(static_cast<size_t>(bins_) * 4, {});
  v_.assign(static_cast<size_t>(bins_) * 8, {});
  for (int32_t b = 0; b < bins_; ++b) {
    w_[static_cast<size_t>(b) * 4] = w_[static_cast<size_t>(b) * 4 + 3] = 1.f;
    for (int k = 0; k < 2; ++k) {
      v_[static_cast<size_t>(b) * 8 + static_cast<size_t>(k) * 4] = 1e-6f;
      v_[static_cast<size_t>(b) * 8 + static_cast<size_t>(k) * 4 + 3] = 1e-6f;
    }
  }
  spec_.assign(static_cast<size_t>(bins_), {});
  rfft_.Reset(static_cast<size_t>(n_));
  tbuf_.assign(static_cast<size_t>(n_), 0.f);
  skip_ = n_ - hop_;
}

void OnlineAuxIva::Push(const float* const* in, int32_t n, std::vector<std::vector<float>>* out) {
  for (int c = 0; c < 2; ++c) pending_[c].insert(pending_[c].end(), in[c], in[c] + n);
  Drain(out);
}

void OnlineAuxIva::Flush(std::vector<std::vector<float>>* out) {
  if (!Active()) return;
  const int32_t p = static_cast<int32_t>(pending_[0].size());
  const int32_t owed = p + (n_ - hop_) - skip_;
  const int32_t need = owed + (hop_ - owed % hop_) % hop_ + skip_ - p;
  const size_t before[2] = {(*out)[0].size(), (*out)[1].size()};
  for (int c = 0; c < 2; ++c) pending_[c].insert(pending_[c].end(), static_cast<size_t>(std::max(0, need)), 0.f);
  Drain(out);
  for (int c = 0; c < 2; ++c) {
    const size_t keep = before[c] + static_cast<size_t>(std::max(0, owed));
    if ((*out)[static_cast<size_t>(c)].size() > keep) (*out)[static_cast<size_t>(c)].resize(keep);
  }
  /* the demixing stays (same microphones in the next stream) */
  const auto w = w_;
  const auto v = v_;
  Clear();
  w_ = w;
  v_ = v;
}

void OnlineAuxIva::Drain(std::vector<std::vector<float>>* out) {
  /* consume whole hops by offset, then drop them at once: a long push no
   * longer moves the rest of the input once per hop */
  head_ = 0;
  while (pending_[0].size() - head_ >= static_cast<size_t>(hop_)) {
    Frame(out);
    head_ += static_cast<size_t>(hop_);
  }
  for (int c = 0; c < 2; ++c) pending_[c].erase(pending_[c].begin(), pending_[c].begin() + static_cast<std::ptrdiff_t>(head_));
  head_ = 0;
}

void OnlineAuxIva::Frame(std::vector<std::vector<float>>* out) {
  const size_t B = static_cast<size_t>(bins_);
  for (int c = 0; c < 2; ++c) {
    auto& b = buf_[c];
    std::move(b.begin() + hop_, b.end(), b.begin());
    std::copy(pending_[c].begin() + static_cast<std::ptrdiff_t>(head_),
              pending_[c].begin() + static_cast<std::ptrdiff_t>(head_ + static_cast<size_t>(hop_)), b.end() - hop_);
    for (int32_t i = 0; i < n_; ++i) tbuf_[static_cast<size_t>(i)] = b[static_cast<size_t>(i)] * win_[static_cast<size_t>(i)];
    rfft_.Forward(tbuf_.data(), x_[c].data());
  }
  /* IP updates: y = W x; r_k = |y_k| over all bins; V_k = a V_k + (1-a) x x^H / r_k;
   * w_k = (W V_k)^-1 e_k, normalised by sqrt(w_k^H V_k w_k); row k of W = w_k^H */
  const float a = forget_, ia = 1.f - forget_;
  std::vector<cf>& vnew = vnew_; /* reused: was allocated per frame */
  vnew.resize(B * 8); /* every element is written below before it is read */
  for (int it = 0; it < iters_; ++it) {
    double r2[2] = {0.0, 0.0};
    for (size_t b = 0; b < B; ++b) {
      const cf* w = &w_[b * 4];
      const cf x0 = x_[0][b], x1 = x_[1][b];
      r2[0] += std::norm(w[0] * x0 + w[1] * x1);
      r2[1] += std::norm(w[2] * x0 + w[3] * x1);
    }
    const float r[2] = {static_cast<float>(std::sqrt(r2[0])) + 1e-6f, static_cast<float>(std::sqrt(r2[1])) + 1e-6f};
    for (size_t b = 0; b < B; ++b) {
      cf* w = &w_[b * 4];
      const cf x0 = x_[0][b], x1 = x_[1][b];
      const cf xx[4] = {x0 * std::conj(x0), x0 * std::conj(x1), x1 * std::conj(x0), x1 * std::conj(x1)};
      for (int k = 0; k < 2; ++k) {
        const cf* vo = &v_[b * 8 + static_cast<size_t>(k) * 4];
        cf* vk = &vnew[b * 8 + static_cast<size_t>(k) * 4];
        for (int i = 0; i < 4; ++i) vk[i] = a * vo[i] + (ia / r[k]) * xx[i];
        /* a floor on the diagonal, relative to the bin's level (high bins
         * carry little energy): keeps W V invertible in silence */
        const float floor_v = 1e-5f * (std::real(vk[0]) + std::real(vk[3])) + 1e-30f;
        vk[0] += floor_v;
        vk[3] += floor_v;
        /* M = W V_k (2 x 2); w_k = M^-1 e_k */
        const cf m00 = w[0] * vk[0] + w[1] * vk[2], m01 = w[0] * vk[1] + w[1] * vk[3];
        const cf m10 = w[2] * vk[0] + w[3] * vk[2], m11 = w[2] * vk[1] + w[3] * vk[3];
        cf det = m00 * m11 - m01 * m10;
        if (std::abs(det) < 1e-20f) det = 1e-20f;
        cf u0, u1; /* column k of M^-1 */
        if (k == 0) {
          u0 = m11 / det;
          u1 = -m10 / det;
        } else {
          u0 = -m01 / det;
          u1 = m00 / det;
        }
        /* u^H V u */
        const float q = std::real(std::conj(u0) * (vk[0] * u0 + vk[1] * u1) + std::conj(u1) * (vk[2] * u0 + vk[3] * u1));
        const float s = 1.f / (std::sqrt(std::max(q, 1e-20f)) + 1e-12f);
        w[k * 2] = std::conj(u0) * s;
        w[k * 2 + 1] = std::conj(u1) * s;
      }
      if (!(std::isfinite(std::abs(w[0])) && std::isfinite(std::abs(w[1])) && std::isfinite(std::abs(w[2])) &&
            std::isfinite(std::abs(w[3])))) { /* never let one bin poison the output */
        w[0] = w[3] = 1.f;
        w[1] = w[2] = 0.f;
      }
    }
  }
  v_.swap(vnew);
  /* outputs with projection back to microphone 1: out_k = A[0][k] (W x)_k, A = W^-1 */
  for (int k = 0; k < 2; ++k) {
    for (size_t b = 0; b < B; ++b) {
      const cf* w = &w_[b * 4];
      cf det = w[0] * w[3] - w[1] * w[2];
      if (std::abs(det) < 1e-20f) det = 1e-20f;
      const cf a0k = (k == 0 ? w[3] : -w[1]) / det; /* A[0][k] */
      spec_[b] = a0k * (w[k * 2] * x_[0][b] + w[k * 2 + 1] * x_[1][b]);
    }
    rfft_.Inverse(spec_.data(), tbuf_.data());
    auto& ola = ola_[k];
    const float scale = 1.f / (static_cast<float>(n_) * norm_);
    for (int32_t i = 0; i < n_; ++i) ola[static_cast<size_t>(i)] += tbuf_[static_cast<size_t>(i)] * win_[static_cast<size_t>(i)] * scale;
    auto& o = (*out)[static_cast<size_t>(k)];
    const int32_t drop = std::min(skip_, hop_);
    o.insert(o.end(), ola.begin() + drop, ola.begin() + hop_);
    std::move(ola.begin() + hop_, ola.end(), ola.begin());
    std::fill(ola.end() - hop_, ola.end(), 0.f);
  }
  skip_ = std::max(0, skip_ - hop_);
}

}  // namespace sherpa_embed_asr

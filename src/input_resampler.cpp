/**
 * @file input_resampler.cpp
 * @brief See input_resampler.hpp. The AVX2 loop gives the portable one's
 *        bits (eight running sums, no fused multiply-add: CMakeLists.txt).
 */
#include "input_resampler.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

#include "cpu_features.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define SEA_X64 1
#if defined(_MSC_VER) && !defined(__clang__)
#define SEA_AVX2
#else
#define SEA_AVX2 __attribute__((target("avx2")))
#endif
#endif

namespace sherpa_embed_asr {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int32_t kZeroCrossings = 16; /* per side, of the lower rate */
constexpr double kCutoff = 0.94;       /* of the lower rate's half */
constexpr int32_t kPhases = 640;       /* the most rows; more would be a table of megabytes */

float Sum8(const float* s) { return ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7])); }

float DotPortable(const float* a, const float* b, int32_t n) {
  float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int32_t i = 0; i < n; i += 8)
    for (int32_t k = 0; k < 8; ++k) s[k] += a[i + k] * b[i + k];
  return Sum8(s);
}

#if defined(SEA_X64)
SEA_AVX2 float DotAvx2(const float* a, const float* b, int32_t n) {
  __m256 v = _mm256_setzero_ps();
  for (int32_t i = 0; i < n; i += 8)
    v = _mm256_add_ps(v, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
  alignas(32) float s[8];
  _mm256_store_ps(s, v);
  return Sum8(s);
}
#endif

}  // namespace

std::shared_ptr<const InputResampler::Filter> InputResampler::Design(int32_t in_rate) {
  auto f = std::make_shared<Filter>();
  const int32_t g = std::gcd(in_rate, kOutRate);
  f->up = kOutRate / g;
  f->down = in_rate / g;
  f->phases = std::min(f->up, kPhases);
  const double ratio = std::max(1.0, static_cast<double>(in_rate) / kOutRate); /* input samples per lower-rate sample */
  f->taps = (static_cast<int32_t>(std::ceil(2.0 * kZeroCrossings * ratio)) + 7) / 8 * 8;
  const int32_t T = f->taps;
  f->rows.resize(static_cast<size_t>(f->phases + 1) * static_cast<size_t>(T));
  std::vector<double> h(static_cast<size_t>(T));
  for (int32_t p = 0; p <= f->phases; ++p) {
    double sum = 0.0;
    for (int32_t k = 0; k < T; ++k) {
      const double t = k - (T / 2 - 1) - static_cast<double>(p) / f->phases;
      const double x = kCutoff / ratio * t;
      const double w = std::fabs(t) >= T / 2 ? 0.0 : 0.5 + 0.5 * std::cos(kPi * t / (T / 2));
      h[static_cast<size_t>(k)] = (std::fabs(x) < 1e-9 ? 1.0 : std::sin(kPi * x) / (kPi * x)) * w;
      sum += h[static_cast<size_t>(k)];
    }
    for (int32_t k = 0; k < T; ++k) /* every phase passes a constant unchanged */
      f->rows[static_cast<size_t>(p) * static_cast<size_t>(T) + static_cast<size_t>(k)] =
          static_cast<float>(h[static_cast<size_t>(k)] / sum);
  }
  return f;
}

InputResampler::InputResampler(std::shared_ptr<const Filter> filter) : f_(std::move(filter)) {
  buf_.assign(static_cast<size_t>(f_->taps / 2 - 1), 0.f); /* before the first sample: silence */
}

void InputResampler::Run(std::vector<float>* out, int64_t limit) {
  const Filter& f = *f_;
  const size_t T = static_cast<size_t>(f.taps);
#if defined(SEA_X64)
  const auto dot = CpuHasAvx2() && !portable_ ? DotAvx2 : DotPortable;
#else
  const auto dot = DotPortable;
#endif
  size_t at = 0;
  while (at + T <= buf_.size() && out_ < limit) {
    const float* x = buf_.data() + at;
    float y;
    if (f.phases == f.up) {
      y = dot(x, f.rows.data() + static_cast<size_t>(phase_) * T, f.taps);
    } else { /* between the two nearest rows */
      const double q = static_cast<double>(phase_) * f.phases / f.up;
      const size_t row = static_cast<size_t>(q);
      const float w = static_cast<float>(q - static_cast<double>(row));
      const float a = dot(x, f.rows.data() + row * T, f.taps), b = dot(x, f.rows.data() + (row + 1) * T, f.taps);
      y = a + (b - a) * w;
    }
    out->push_back(y);
    ++out_;
    const int64_t next = static_cast<int64_t>(phase_) + f.down;
    at += static_cast<size_t>(next / f.up);
    phase_ = static_cast<int32_t>(next % f.up);
  }
  buf_.erase(buf_.begin(), buf_.begin() + static_cast<std::ptrdiff_t>(at)); /* a step is shorter than the filter */
}

void InputResampler::Push(const float* x, int32_t n, std::vector<float>* out) {
  buf_.insert(buf_.end(), x, x + n);
  in_ += n;
  Run(out, INT64_MAX);
}

void InputResampler::Flush(std::vector<float>* out) {
  if (in_ <= 0) return;
  buf_.insert(buf_.end(), static_cast<size_t>(f_->taps), 0.f);
  Run(out, (in_ * f_->up + f_->down - 1) / f_->down);
}

}  // namespace sherpa_embed_asr

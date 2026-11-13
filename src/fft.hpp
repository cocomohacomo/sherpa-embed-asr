/**
 * @file fft.hpp
 * @brief Small FFTs for the multichannel front end (cross-talk canceller,
 *        AuxIVA, the auto analysis). Internal; not installed.
 *
 * RealFft: n real samples <-> n/2 + 1 bins, through one complex FFT of n/2
 * (split real/imaginary arrays, per-stage twiddle tables: the inner loops
 * vectorize). The inverse is unnormalized (n times the signal), like Fft().
 */
#ifndef SHERPA_EMBED_ASR_FFT_HPP_
#define SHERPA_EMBED_ASR_FFT_HPP_

#include <complex>
#include <cstdint>
#include <vector>

namespace sherpa_embed_asr {

/* In-place radix-2 complex FFT on split arrays (m a power of two); the
 * inverse without the 1/m. Plans are cached per size and thread. */
void FftSplit(float* re, float* im, size_t m, bool inverse);

class RealFft {
 public:
  explicit RealFft(size_t n = 0) { Reset(n); }
  void Reset(size_t n);
  size_t Size() const { return n_; }
  /* in: n samples -> out: n/2 + 1 bins (exp(-i ...)) */
  void Forward(const float* in, std::complex<float>* out);
  /* in: n/2 + 1 bins (hermitian half) -> out: n samples, times n */
  void Inverse(const std::complex<float>* in, float* out);

 private:
  size_t n_ = 0, m_ = 0;
  std::vector<float> zr_, zi_, wr_, wi_; /* wr/wi: exp(-2 pi i k / n), k <= m */
};

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_FFT_HPP_ */

/**
 * @file aux_iva.hpp
 * @brief Online AuxIVA for two microphones a few centimetres apart
 *        (input_mode=array, docs/MULTICHANNEL_PLAN.md §1e). Internal.
 *
 * Blind source separation in the STFT domain (2048-point frames, hop 512):
 * per frequency a 2 x 2 demixing matrix, updated every hop by the
 * auxiliary-function (IP) rule with a Laplace source model and exponential
 * forgetting (about 3 s of memory). Two outputs, each scaled back to how
 * microphone 1 hears it (projection back). Causal; the output is aligned
 * with the input (the STFT's warm-up is dropped; Flush returns the tail).
 * Unlike a beam toward a speaker (0.6-1.3 dB apart at 10 cm), demixing steers
 * nulls at the other voice: about 6 dB apart even at 2 cm (simulated room).
 */
#ifndef SHERPA_EMBED_ASR_AUX_IVA_HPP_
#define SHERPA_EMBED_ASR_AUX_IVA_HPP_

#include <complex>
#include <cstdint>
#include <vector>

#include "fft.hpp"

namespace sherpa_embed_asr {

class OnlineAuxIva {
 public:
  void Init(int32_t nfft = 2048, float forget = 0.99f, int32_t iters = 2);
  bool Active() const { return n_ > 0; }
  /* in[0], in[1]: n samples; out[0], out[1] get the samples that are ready */
  void Push(const float* const* in, int32_t n, std::vector<std::vector<float>>* out);
  void Flush(std::vector<std::vector<float>>* out);

 private:
  using cf = std::complex<float>;
  void Frame(std::vector<std::vector<float>>* out);
  void Clear();
  int32_t n_ = 0, hop_ = 0, bins_ = 0, iters_ = 2;
  float forget_ = 0.99f;
  std::vector<float> win_;
  float norm_ = 1.f;
  std::vector<float> buf_[2], pending_[2], ola_[2];
  size_t head_ = 0; /* hops of pending_ consumed in this Drain */
  std::vector<std::complex<float>> vnew_; /* Frame scratch */
  void Drain(std::vector<std::vector<float>>* out);
  /* per bin: demixing W (row k = output k), auxiliary V_k (Hermitian) */
  std::vector<cf> w_;  /* bins * 4: w00 w01 w10 w11 */
  std::vector<cf> v_;  /* bins * 2 * 4 */
  std::vector<cf> x_[2], spec_;
  RealFft rfft_;
  std::vector<float> tbuf_;
  int32_t skip_ = 0;
};

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_AUX_IVA_HPP_ */

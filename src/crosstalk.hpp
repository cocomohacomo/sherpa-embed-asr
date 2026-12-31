/**
 * @file crosstalk.hpp
 * @brief Cross-talk cancellation for one-microphone-per-speaker input
 *        (docs/MULTICHANNEL_PLAN.md): each channel minus the other channels
 *        through adaptive filters (subband NLMS, as echo cancellers do).
 *        Internal; not installed.
 */
#ifndef SHERPA_EMBED_ASR_CROSSTALK_HPP_
#define SHERPA_EMBED_ASR_CROSSTALK_HPP_

#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "fft.hpp"
#include "own_voice.hpp"

namespace sherpa_embed_asr {

/* In-place radix-2 FFT (n a power of two); inverse without the 1/n. */
void Fft(std::vector<std::complex<float>>& a, bool inverse);

/*
 * Streaming: Push n samples of every channel, get n samples of every
 * channel back, aligned with the input (the first nfft - hop output samples
 * of the stream are the STFT's warm-up and are not returned, so output
 * sample i is input sample i; Flush returns the held tail).
 *
 * A filter j <- k adapts only while channel k carries its speaker and
 * channel j does not (OwnVoiceDetector on the raw input), so a channel's
 * own voice is never learned as cross-talk; in overlaps the filters are
 * applied, not adapted.
 */
class CrosstalkCanceller {
 public:
  void Init(int32_t channels, int32_t taps = 32, float mu = 0.3f, float margin_db = 6.f);
  bool Active() const { return C_ > 1; }
  /* tests: the portable loops on a machine with AVX2 */
  void SetPortable(bool on) { portable_ = on; }
  void Clear(bool preserve_filters = false);
  /* in[c]: n samples; out[c] gets the samples that are ready appended */
  void Push(const float* const* in, int32_t n, std::vector<std::vector<float>>* out);
  /* the held tail (nfft - hop samples per channel) */
  void Flush(std::vector<std::vector<float>>* out);

 private:
  static constexpr int32_t kN = 512;
  static constexpr int32_t kHop = 128;
  static constexpr int32_t kBins = kN / 2 + 1;
  static constexpr int32_t kEnv = 38; /* hops in ~300 ms */
  void Frame(std::vector<std::vector<float>>* out);
  int32_t C_ = 0, taps_ = 32;
  float mu_ = 0.3f, delta_ = 3.f;
  std::vector<float> win_;
  std::vector<std::vector<float>> in_buf_;  /* last kN input samples per channel */
  std::vector<std::vector<float>> pending_; /* input not yet a full hop */
  size_t head_ = 0;                          /* hops of pending_ consumed in this Drain */
  void Drain(std::vector<std::vector<float>>* out);
  std::vector<std::vector<float>> ola_;     /* overlap-add accumulator per channel (kN) */
  /* X history, real and imaginary parts apart (vectorizable loops):
   * [(channel * taps + tap) * kBins + bin], newest tap at hist_pos_ */
  std::vector<float> hre_, him_;
  int32_t hist_pos_ = 0;
  /* W: [((target * (C-1) + ref index) * taps + tap) * kBins + bin] */
  std::vector<float> wre_, wim_;
  /* per hop: each reference's power over the taps (NLMS step), the error */
  std::vector<float> pow_, step_, ere_, eim_, db_;
  bool portable_ = false;
  std::vector<uint8_t> own_flag_, explained_, quiet_;
  OwnVoiceDetector own_; /* adaptation guard on the raw levels per hop */
  int64_t hops_ = 0;
  int32_t skip_ = 0; /* warm-up output samples still to drop */
  RealFft rfft_{kN};
  std::vector<float> tbuf_ = std::vector<float>(kN);
  std::vector<std::complex<float>> spec_ = std::vector<std::complex<float>>(kBins);
};

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_CROSSTALK_HPP_ */

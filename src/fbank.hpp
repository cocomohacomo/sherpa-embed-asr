/**
 * @file fbank.hpp
 * @brief The 80-band log-mel features the recognizer and the CAM++ speaker model take
 *        (Kaldi's: 16 kHz training convention, 20 Hz - Nyquist-400 Hz, frames at both edges). Internal header.
 *
 * kaldi-native-fbank's window, spectrum and mel functions, the same numbers bit for bit as its
 * OnlineFbank; the FFT plan and the mel bank are made once, not for every frame / every decode.
 */
#ifndef SHERPA_EMBED_ASR_FBANK_HPP_
#define SHERPA_EMBED_ASR_FBANK_HPP_

#include <cstdint>
#include <memory>
#include <vector>

namespace sherpa_embed_asr {

class Fbank {
 public:
  static constexpr int32_t kBins = 80;

  explicit Fbank(int32_t sample_rate);
  ~Fbank();
  Fbank(const Fbank&) = delete;
  Fbank& operator=(const Fbank&) = delete;

  /** The whole clip → frames × kBins, one frame per 10 ms. Any number of threads at once. */
  std::vector<float> Compute(const float* samples, int32_t n, int32_t* frames) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_FBANK_HPP_ */

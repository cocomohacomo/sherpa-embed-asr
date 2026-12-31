/**
 * @file input_resampler.hpp
 * @brief Streaming conversion of the pushed audio to the engine's 16 kHz
 *        (option input_sample_rate / AsrConfig.sample_rate): polyphase
 *        windowed-sinc low-pass, one per input channel. Internal.
 */
#ifndef SHERPA_EMBED_ASR_INPUT_RESAMPLER_HPP_
#define SHERPA_EMBED_ASR_INPUT_RESAMPLER_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace sherpa_embed_asr {

/*
 * Output sample i is the input at time i / 16000 s: no delay on the time
 * axis; the last half filter (1 ms at 48 kHz) is held until more input or
 * Flush. The output does not depend on how the input is cut into pushes.
 */
class InputResampler {
 public:
  static constexpr int32_t kOutRate = 16000;
  static constexpr int32_t kMinRate = 1000, kMaxRate = 768000; /* as the file decoder */

  /* the filter for one input rate, shared by the channels */
  struct Filter {
    int32_t up = 1, down = 1; /* 16000 / rate in lowest terms */
    int32_t phases = 1;       /* rows - 1; up, or kPhases (interpolated) for odd rates */
    int32_t taps = 0;
    std::vector<float> rows; /* (phases + 1) x taps */
  };
  static std::shared_ptr<const Filter> Design(int32_t in_rate);

  explicit InputResampler(std::shared_ptr<const Filter> filter);
  /* appends the samples that are ready */
  void Push(const float* x, int32_t n, std::vector<float>* out);
  /* the held tail: ceil(input * 16000 / rate) samples in all */
  void Flush(std::vector<float>* out);
  void SetPortable(bool on) { portable_ = on; } /* tests */

 private:
  void Run(std::vector<float>* out, int64_t limit);
  std::shared_ptr<const Filter> f_;
  std::vector<float> buf_; /* input from the next output's first tap on */
  int32_t phase_ = 0;      /* 0 .. up - 1 */
  int64_t in_ = 0, out_ = 0;
  bool portable_ = false;
};

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_INPUT_RESAMPLER_HPP_ */

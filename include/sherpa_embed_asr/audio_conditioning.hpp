/**
 * @file audio_conditioning.hpp
 * @brief Light adaptive input conditioning before VAD + Zipformer
 *        (docs/AUDIO_CONDITIONING.md). No neural network, no latency, no
 *        allocation per call: a 60 Hz high-pass, a gain for clearly quiet
 *        speech, an optional mains-hum notch, and the measurements behind
 *        them (speech / noise level, hum, clipped samples).
 *
 * Python reference: python/sherpa_embed_asr/audio_conditioning.py (same
 * formulas, same order; tests compare them).
 */
#ifndef SHERPA_EMBED_ASR_AUDIO_CONDITIONING_HPP_
#define SHERPA_EMBED_ASR_AUDIO_CONDITIONING_HPP_

#include <array>
#include <utility>
#include <vector>
#include <cstddef>
#include <cstdint>

namespace sherpa_embed_asr {

struct AudioConditioningParams {
  double hpf_hz = 60.0;             /* 0 = off */
  bool gain = true;
  double gain_below_dbfs = -35.0;   /* raise only speech quieter than this (clean ~ -27 dBFS) */
  double gain_release_dbfs = -32.0; /* ... until it is louder than this */
  double target_dbfs = -28.0;       /* active speech level to raise toward */
  double max_gain_db = 20.0;
  bool notch = false;               /* did not help (docs §3): measured, not filtered */
  double notch_q = 30.0;
  double hum_ratio = 0.5;           /* hum power / window power on non-speech frames */
  double hum_min_dbfs = -60.0;
  double hum_on_sec = 1.0;
  double hum_off_sec = 3.0;
  /* ProcessSplit only: the gain goes to the VAD feed alone (the Zipformer is
   * level-robust, the VAD is not: docs/VAD_TUNING.md), plus an optional
   * extra high-pass on the VAD feed */
  double vad_hpf_hz = 0.0;
  bool asr_filter = true; /* ProcessSplit: false = the ASR gets the input untouched */
};

struct AudioConditioningStats {
  double gain_db = 0.0;      /* current */
  double speech_dbfs = -90.0; /* active speech level (after the high-pass) */
  double noise_dbfs = -90.0;  /* noise floor */
  double hum_hz = 0.0;       /* measured mains hum (0 = none) */
  int64_t clipped = 0;       /* input samples at full scale */
  int64_t frames = 0;        /* 10 ms blocks analysed */
  int64_t speech_frames = 0;
};

class AudioConditioner {
 public:
  void Init(const AudioConditioningParams& p);
  void Reset(); /* filters and measurements back to the start (new input) */
  /** In place, any length; the 10 ms analysis decides for the samples after it. */
  void Process(float* x, size_t n);
  /** Two outputs from one input: @p asr without the gain (high-pass, notch),
   *  @p vad with it (+ vad_hpf_hz). Same analysis and state as Process. */
  void ProcessSplit(const float* in, float* asr, float* vad, size_t n);
  const AudioConditioningStats& Stats() const { return st_; }
  /** Per 10 ms block analysed during the last Process / ProcessSplit call:
   *  (index of the block's last sample in that call, energy after the high-pass, dBFS).
   *  Filled only after EnableFrameLog(true). */
  void EnableFrameLog(bool on) { log_frames_ = on; }
  const std::vector<std::pair<size_t, float>>& FrameLog() const { return frame_log_; }
  bool Enabled() const { return enabled_; }

 private:
  struct Biquad {
    double b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0;
    double x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    double Run(double x) {
      const double y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
      x2 = x1;
      x1 = x;
      y2 = y1;
      y1 = y;
      return y;
    }
    void Clear() { x1 = x2 = y1 = y2 = 0; }
  };
  static constexpr int kBlock = 160;
  static constexpr int kHumWin = 512;
  void Analyse();
  void Hum();
  static Biquad HighPass(double fc);
  static Biquad Notch(double f0, double q);

  AudioConditioningParams p_;
  bool enabled_ = false;
  bool log_frames_ = false;
  std::vector<std::pair<size_t, float>> frame_log_;
  size_t call_i_ = 0;
  Biquad hpf_;
  Biquad vad_hpf_;
  std::array<Biquad, 3> notch_;
  bool notch_on_ = false;
  AudioConditioningStats st_;
  bool gain_on_ = false;
  double gain_lin_ = 1.0;
  double peak_db_ = -90.0, speech_e_ = 1e-9;
  double hum_seen_[2] = {0, 0}; /* 50, 60 Hz */
  double hum_gone_ = 0.0;
  std::array<double, kBlock> raw_{}, hp_{};
  int fill_ = 0;
  std::array<double, kHumWin> win_{}; /* ring of the high-passed signal */
  int win_pos_ = 0, win_fill_ = 0;
};

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_AUDIO_CONDITIONING_HPP_ */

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

namespace sherpa_embed_asr {

/*
 * Which channels carry their own speaker, frame by frame (one microphone
 * per speaker). Channel k does while its level is margin dB above what the
 * other channels are expected to leak into it (their max over the last
 * env frames + the leak gain from each) and 15 dB above its own noise
 * floor (10th percentile of the last 10 s). The leak gains are learned
 * from frames where one channel is clearly the loudest (20th percentile
 * of the level differences: in overlapped speech the other channel's own
 * voice raises the difference, never lowers it), so microphones with other
 * gains and quieter voices are handled. Used by the gate (10 ms frames, after the canceller) and by
 * the canceller's adaptation guard (its hops, raw input).
 */
class OwnVoiceDetector {
 public:
  void Init(int32_t channels, int32_t env_frames, int32_t frames_per_sec);
  int32_t Channels() const { return C_; }
  /* own[k]: channel k carries its speaker; explained[k] (optional): its
   * level is no more than 3 dB above the leak expected from the others
   * (safe to learn cross-talk into it) */
  void Update(const float* db, float margin_db, uint8_t* own, uint8_t* explained = nullptr);
  float Leak(int32_t k, int32_t j) const { return leak_[static_cast<size_t>(k)][static_cast<size_t>(j)]; }

 private:
  int32_t C_ = 0, env_ = 1, fps_ = 100;
  int64_t frames_ = 0;
  std::vector<std::vector<float>> recent_;
  std::vector<float> recent_max_;
  std::vector<std::vector<float>> floor_hist_;
  std::vector<float> floor_;
  std::vector<std::vector<float>> leak_;
  std::vector<std::vector<std::vector<float>>> leak_samples_;
  std::vector<std::vector<size_t>> leak_pos_;
};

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
  void Clear();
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
  std::vector<std::vector<float>> ola_;     /* overlap-add accumulator per channel (kN) */
  /* X history: [channel][tap][bin], newest at hist_pos_ */
  std::vector<std::vector<std::vector<std::complex<float>>>> hist_;
  int32_t hist_pos_ = 0;
  /* W: [target][ref index][tap][bin] */
  std::vector<std::vector<std::vector<std::vector<std::complex<float>>>>> w_;
  OwnVoiceDetector own_; /* adaptation guard on the raw levels per hop */
  int64_t hops_ = 0;
  int32_t skip_ = 0; /* warm-up output samples still to drop */
  std::vector<std::complex<float>> fft_;
};

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_CROSSTALK_HPP_ */

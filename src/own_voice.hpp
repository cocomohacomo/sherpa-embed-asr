/**
 * @file own_voice.hpp
 * @brief Own-voice detection for one microphone per speaker
 *        (docs/MULTICHANNEL_PLAN.md): the gate and the cross-talk
 *        canceller's adaptation guard. Internal; not installed.
 */
#ifndef SHERPA_EMBED_ASR_OWN_VOICE_HPP_
#define SHERPA_EMBED_ASR_OWN_VOICE_HPP_

#include <cstddef>
#include <cstdint>
#include <vector>

namespace sherpa_embed_asr {

/*
 * Which channels carry their own speaker, frame by frame (one microphone
 * per speaker). All levels are taken above each channel's noise floor
 * (10th percentile of the last 10 s; the frame's power minus the floor's),
 * so a room's fan or air conditioning does not hide quiet speech. Channel k
 * carries its speaker while that level is margin dB above what the other
 * channels are expected to leak into it (their max over the last env
 * frames + the leak gain from each) and kOwnDb above its noise floor; a
 * leak buried in k's noise is learned as being at the floor. The leak gains are learned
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
   * level is no more than 3 dB above the leak expected from the others,
   * and something was heard above its noise in the last env frames (there
   * is cross-talk to learn, and only cross-talk); quiet[k] (optional):
   * nothing was heard above its noise in the last env frames */
  void Update(const float* db, float margin_db, uint8_t* own, uint8_t* explained = nullptr, uint8_t* quiet = nullptr);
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
  std::vector<float> clean_; /* this frame's levels above the noise floor */
  /* own voice: this far above the noise floor; leak learning: the loudest
   * channel this far above its floor (both on the levels above the floor;
   * docs/MULTICHANNEL_PLAN.md §1d: fans / air conditioning at -45..-38 dBFS) */
  static constexpr float kOwnDb = 3.f;
  static constexpr float kLearnDb = 8.f;
};

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_OWN_VOICE_HPP_ */

/**
 * @file diarization.hpp
 * @brief Unbounded online cosine clustering → anonymous spk_N.
 *
 * Mirrors suite online centroids but does NOT hard-cap at MAX_SPEAKERS=3.
 * soft_cap is an RSS memory guard (LRU merge into nearest neighbor).
 */
#ifndef ASR_SHERPA_LFM_DIARIZATION_HPP_
#define ASR_SHERPA_LFM_DIARIZATION_HPP_

#include <cstdint>
#include <string>
#include <vector>

namespace asr_sherpa_lfm {

struct DiarizationOptions {
  float similarity_threshold = 0.55f;
  int32_t soft_cap = 32;       /* 0 → default 32 */
  int32_t max_speakers = 0;    /* 0 = unbounded aside from soft_cap */
  int32_t speaker_memory = 50;
  float speaker_gap_seconds = 1.0f;
  int32_t sample_rate = 16000;
  int32_t n_bands = 32;
};

class OnlineSpeakerClusterer {
 public:
  explicit OnlineSpeakerClusterer(DiarizationOptions opt = {});

  void Reset();
  void SetSoftCap(int32_t max_prototypes);
  int32_t SpeakerCount() const {
    return static_cast<int32_t>(prototypes_.size());
  }

  /** Assign spk_N for a PCM segment; fail-open via gap fill / new id. */
  std::string Assign(const float* samples,
                     int32_t num_samples,
                     double t0,
                     double t1);

  const DiarizationOptions& Options() const { return opt_; }

 private:
  struct Prototype {
    std::string spk_id;
    std::vector<float> centroid;
    float weight = 1.f;
    double last_end = 0.0;
    int64_t touch = 0;
  };

  DiarizationOptions opt_;
  std::vector<Prototype> prototypes_;
  int32_t next_id_ = 0;
  int64_t touch_ = 0;
  std::string last_spk_;
  double last_end_ = -1e9;

  std::vector<float> Embed(const float* samples, int32_t n) const;
  std::string NewSpeaker(const std::vector<float>& emb, double t1);
  std::string GapOrNew(double t0, double t1);
  void EnforceSoftCap();
  static void L2Normalize(std::vector<float>* v);
  static float Dot(const std::vector<float>& a, const std::vector<float>& b);
};

}  // namespace asr_sherpa_lfm

#endif  /* ASR_SHERPA_LFM_DIARIZATION_HPP_ */

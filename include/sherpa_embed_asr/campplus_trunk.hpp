/**
 * @file campplus_trunk.hpp
 * @brief Opt-in CAM++ trunk/head embedder (Phase 21 P2).
 *
 * Uses kaldi-native-fbank + the same libonnxruntime.so that sherpa-onnx
 * ships (headers under third_party/ort_c_api). Default product path
 * stays SherpaOnnxSpeakerEmbeddingExtractor; enable with
 * diarization.embed_backend=trunk after preparing split models via
 * scripts/split_campplus_trunk.py.
 */
#ifndef SHERPA_EMBED_ASR_CAMPPLUS_TRUNK_HPP_
#define SHERPA_EMBED_ASR_CAMPPLUS_TRUNK_HPP_

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace sherpa_embed_asr {

struct CampplusTrunkOptions {
  std::string trunk_model;
  std::string head_model;
  int32_t sample_rate = 16000;
  int32_t num_threads = 1;
  /* When true, EmbedWindows runs one trunk on the whole utterance and
   * crops features per window (RTF path). When false, each window gets
   * its own trunk+head (exact vs full ONNX on the same fbank). */
  bool share_trunk = true;
};

/**
 * Kaldi fbank (snip_edges=false, high_freq=-400, global mean) → CAM++
 * trunk → head → L2-normalized 192-d embedding.
 */
class CampplusTrunkEmbedder {
 public:
  CampplusTrunkEmbedder();
  ~CampplusTrunkEmbedder();
  CampplusTrunkEmbedder(const CampplusTrunkEmbedder&) = delete;
  CampplusTrunkEmbedder& operator=(const CampplusTrunkEmbedder&) = delete;

  bool Load(const CampplusTrunkOptions& opt, std::string* err);
  bool Loaded() const;

  /** One clip → embedding (always per-clip trunk+head). */
  std::vector<float> Embed(const float* samples, int32_t n) const;

  /**
   * Many fixed-length windows on one utterance. With share_trunk, one
   * trunk forward + cropped heads (utterance-level CMN). Otherwise each
   * window is embedded alone (window-level CMN, matches Embed()).
   * starts are sample offsets; each window is [start, start+win).
   */
  std::vector<std::vector<float>> EmbedWindows(
      const float* audio, int32_t n, const std::vector<int32_t>& starts,
      int32_t win) const;

  /**
   * Per-window trunk+head on one utterance-normalized fbank (no crop).
   * Same CMN as share_trunk=true; used to gate crop parity in smoke tests.
   */
  std::vector<std::vector<float>> EmbedWindowsPerTrunk(
      const float* audio, int32_t n, const std::vector<int32_t>& starts,
      int32_t win) const;

  /** Exposed for smoke tests: fbank frames after global mean (T x 80). */
  std::vector<float> FbankFrames(const float* samples, int32_t n,
                                 int32_t* num_frames) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/** Write src optimized by this onnxruntime (graph level "basic") to dst:
 *  the same outputs, a shorter session creation (docs/DOWNSIZING.md §5). */
bool OptimizeOnnxModel(const std::string& src, const std::string& dst, std::string* err);

}  // namespace sherpa_embed_asr

#endif  /* SHERPA_EMBED_ASR_CAMPPLUS_TRUNK_HPP_ */

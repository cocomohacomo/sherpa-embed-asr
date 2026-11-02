/**
 * @file segmentation.hpp
 * @brief pyannote segmentation-3.0 forward pass in plain C++ (no extra ORT).
 *
 * Mirrors python/sherpa_embed_asr/segmentation.py: weights are read straight
 * from sherpa-onnx's model.onnx by a minimal protobuf reader; the forward
 * pass (SincNet, 4x BiLSTM(128), linear, 7-class powerset log-softmax) runs
 * on float32 loops. Output: one powerset class per 270-sample frame.
 */
#ifndef SHERPA_EMBED_ASR_SEGMENTATION_HPP_
#define SHERPA_EMBED_ASR_SEGMENTATION_HPP_

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace sherpa_embed_asr {

constexpr int32_t kSegFrameShift = 270;
constexpr int32_t kSegFrameSize = 991;
constexpr int32_t kSegWindow = 160000;

struct Tensor {
  std::vector<int64_t> dims;
  std::vector<float> data;
};

/** float32 graph initializers in file order. */
bool ReadOnnxInitializers(const std::string& path,
                          std::vector<std::pair<std::string, Tensor>>* out,
                          std::string* error);

/** Powerset class → local speakers (size 0..2). */
int32_t PowersetSize(int32_t cls);
bool PowersetHas(int32_t cls, int32_t spk);
int32_t PowersetSingle(int32_t cls); /* speaker id if size==1 else -1 */

class PyannoteSegmenter {
 public:
  bool Load(const std::string& model_path, std::string* error);
  bool Loaded() const { return loaded_; }
  /** (frames x 7) log-probabilities for one chunk (row-major). */
  std::vector<float> LogProbs(const float* audio, int32_t n,
                              int32_t* frames) const;
  /** argmax class per frame; 10 s windows / 5 s hop for long input. */
  std::vector<int32_t> Frames(const float* audio, int32_t n) const;

 private:
  struct Lstm {
    std::vector<float> w;  /* (2, 4H, In) */
    std::vector<float> r;  /* (2, 4H, H) */
    std::vector<float> b;  /* (2, 8H) */
    int32_t in = 0;
  };
  bool loaded_ = false;
  std::vector<float> sinc_;  /* (80, 1, 251) */
  std::vector<float> conv_w_[2], conv_b_[2];
  std::vector<float> norm_w_[3], norm_b_[3];
  float wav_w_ = 1.f, wav_b_ = 0.f;
  Lstm lstm_[4];
  std::vector<float> lin_w_[2], lin_b_[2];  /* (in, out) */
  std::vector<float> cls_w_, cls_b_;
  int32_t lin_in_[2] = {0, 0}, lin_out_[2] = {0, 0}, cls_in_ = 0;
};

}  // namespace sherpa_embed_asr

#endif  /* SHERPA_EMBED_ASR_SEGMENTATION_HPP_ */

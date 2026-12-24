/**
 * @file swoosh_fusion.hpp
 * @brief Zipformer encoders, 25-30 % faster: the Swoosh activation as one operator. Internal header.
 *
 * The exported ONNX graphs compute Swoosh, log(1 + exp(x - off)) - slope * x - c, with ten
 * elementwise operators (one of them a slow Log) about a hundred times per run: a third of the
 * encoder's time. The model file is mapped into memory and, in that copy only, each group becomes
 * one custom operator (AVX2 where the CPU has it, portable code otherwise). Weights are untouched;
 * the results differ from the original graph by rounding, as they do between two CPUs.
 */
#ifndef SHERPA_EMBED_ASR_SWOOSH_FUSION_HPP_
#define SHERPA_EMBED_ASR_SWOOSH_FUSION_HPP_

#include <cstddef>
#include <cstdint>
#include <string>

struct OrtApi;
struct OrtSessionOptions;
struct OrtStatus;
struct OrtCustomOpDomain;

namespace sherpa_embed_asr {

struct SwooshParams {
  float off = 0.f, slope = 0.f, c = 0.f;
};

/** y = log(1 + exp(x - off)) - slope * x - c. x and y may be the same array. */
void Swoosh(const float* x, float* y, size_t n, const SwooshParams& p);

/** log(sum(exp(x))). */
float LogSumExp(const float* x, size_t n);

/** The first index >= i with x[index] > limit (n: none). */
size_t NextAbove(const float* x, size_t i, size_t n, float limit);

/** A model file mapped copy-on-write: writes stay in memory. */
class MappedModel {
 public:
  MappedModel() = default;
  ~MappedModel();
  MappedModel(const MappedModel&) = delete;
  MappedModel& operator=(const MappedModel&) = delete;
  bool Open(const std::string& utf8_path);
  uint8_t* data() const { return data_; }
  size_t size() const { return size_; }

 private:
  uint8_t* data_ = nullptr;
  size_t size_ = 0;
};

/** Fuse every Swoosh of the ONNX model in place (its size does not change). Returns how many;
 * 0 leaves the bytes as they were (another activation, a layout this does not know). */
int FuseSwoosh(uint8_t* model, size_t size);

/** Make the fused operator known to a session. The domain is the caller's to release after the
 * session (api->ReleaseCustomOpDomain). */
OrtStatus* RegisterSwoosh(const OrtApi* api, OrtSessionOptions* options, OrtCustomOpDomain** domain);

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_SWOOSH_FUSION_HPP_ */

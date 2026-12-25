/**
 * @file transducer.hpp
 * @brief Runs a sherpa-onnx offline transducer (Zipformer: encoder / decoder / joiner + tokens.txt)
 *        on onnxruntime directly. Internal header.
 *
 * The searches are sherpa-onnx's greedy_search and modified_beam_search with its hotword graph:
 * same scores, same text. What differs is the work: the prediction network runs once per new
 * two-token context instead of for every path of every 40 ms frame, paths that end in the same
 * tokens share a row of the joiner, the small networks do not wake
 * a thread pool, the softmax is vectorised and nothing is sorted; the encoder runs with fused
 * activations (swoosh_fusion.hpp). One model serves greedy and beam decodes, with or without
 * hotwords, from any number of threads.
 */
#ifndef SHERPA_EMBED_ASR_TRANSDUCER_HPP_
#define SHERPA_EMBED_ASR_TRANSDUCER_HPP_

#include <cstdint>
#include <memory>
#include <string>

#include "asr_model.hpp"

namespace sherpa_embed_asr {

class Transducer {
 public:
  /** nullptr with *why when this build or this model cannot be run here (byte-level BPE tokens,
   * other inputs, no onnxruntime access): the caller uses sherpa-onnx. */
  static std::shared_ptr<const Transducer> Load(const TransducerFiles& files, int32_t threads, std::string* why);

  ~Transducer();
  Transducer(const Transducer&) = delete;
  Transducer& operator=(const Transducer&) = delete;

  /** Decode 16 kHz mono audio. hotwords: one "phrase :score" per line (beam search only); a line
   * with a character the model does not have is left out. use: asr_model.hpp. Throws std::runtime_error. */
  void Decode(const float* audio, int32_t n, const DecodeSpec& spec, const std::string& hotwords, RawDecode* out,
              Encoding use = Encoding::kOnce) const;

  /** Give the memory the encoder's longest pieces needed back to the system (onnxruntime keeps it
   * otherwise). Between decodes or beside them; costs one decode of half a second of silence. */
  void ReleaseMemory() const;

  /** Activations fused in the encoder (0: it runs as exported). */
  int FusedActivations() const;

 private:
  Transducer();
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_TRANSDUCER_HPP_ */

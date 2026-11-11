/**
 * @file ngram_scorer.hpp
 * @brief Character n-gram (interpolated Kneser-Ney) — the small scorer of the
 *        正文化 stage (docs/SEIBUNKA_TINY.md). No llama.cpp, no model weights:
 *        sorted 32-bit fingerprints of the n-grams and their histories with
 *        log-quantized counts ("SBNGRAM1", scripts/train_char_ngram.py --bin).
 *
 * Python reference: scripts/train_char_ngram.py CharNgram (same hash, same
 * formula; tests compare them).
 */
#ifndef SHERPA_EMBED_ASR_NGRAM_SCORER_HPP_
#define SHERPA_EMBED_ASR_NGRAM_SCORER_HPP_

#include <cstdint>
#include <string>
#include <vector>

#include "sherpa_embed_asr/text_scorer.hpp"

namespace sherpa_embed_asr {

class NgramScorer : public TextScorer {
 public:
  bool Load(const std::string& path, std::string* err);
  bool Loaded() const override { return order_ > 0; }
  double LogLikAfter(const std::string& prefix, const std::string& text) override;
  /** log P(c_i | c_<i) for each char of BOS + prefix + text at positions >= start. */
  double LogLikU32(const std::u32string& s, size_t start) const;
  /** log P(text) from the sentence start (the light correction's choice). */
  double LogLik(const std::string& text) { return LogLikAfter("", text); }
  /** -log P of each code point of @p text from the sentence start (detection). */
  std::vector<double> Surprisal(const std::string& text) const;
  int32_t Order() const { return order_; }
  size_t Bytes() const { return bytes_; }

 private:
  struct Table {
    std::vector<uint32_t> keys;
    std::vector<float> a, b; /* count (n-grams) or history count, distinct continuations */
    float Find(uint32_t key, float* second = nullptr) const;
  };
  double Prob(const std::u32string& s, size_t i) const;

  int32_t order_ = 0;
  double vocab_ = 0.0, total1_ = 0.0;
  std::vector<double> discount_; /* by order */
  std::vector<Table> grams_, hists_; /* by order (index 0 unused) */
  size_t bytes_ = 0;
};

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_NGRAM_SCORER_HPP_ */

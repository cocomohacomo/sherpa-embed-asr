/**
 * @file text_scorer.hpp
 * @brief Sentence scorer of the 正文化 stage: log P(text | prefix).
 *
 * Two implementations: LfmScorer (LFM2.5 through llama.cpp) and NgramScorer
 * (a character n-gram, docs/SEIBUNKA_TINY.md). Not thread-safe: one scorer
 * per worker thread.
 */
#ifndef SHERPA_EMBED_ASR_TEXT_SCORER_HPP_
#define SHERPA_EMBED_ASR_TEXT_SCORER_HPP_

#include <string>

namespace sherpa_embed_asr {

class TextScorer {
 public:
  virtual ~TextScorer() = default;
  virtual bool Loaded() const = 0;
  /** log P(text | prefix) (natural log); NaN when it cannot score. */
  virtual double LogLikAfter(const std::string& prefix, const std::string& text) = 0;
};

}  // namespace sherpa_embed_asr

#endif /* SHERPA_EMBED_ASR_TEXT_SCORER_HPP_ */

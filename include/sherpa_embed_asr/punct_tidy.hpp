/**
 * @file punct_tidy.hpp
 * @brief Around the punctuation model (docs/POSTPROCESS.md):
 *
 * Before: symbols the recognizer wrote that the model must not see or
 * would drop — caption brackets ［］〈〉《》【】 (TV-subtitle habits of the
 * training data) go away with their char times; 「・」 between words, a
 * decimal point between numerals and 「⁉ ！ ？」 are remembered.
 *
 * After: the remembered symbols go back where they were (the model's marks
 * at that spot give way; 「⁉」 is written 「？」), and commas a reader finds
 * wrong are taken out:
 *  - inside a word, by a masked estimate with the character n-gram: the
 *    sentence with and without the comma; much less likely with it
 *    (一、般的 −19, 中、村家 −14, 力強い、走り −8; 瞬間、異臭 0, 昨日、私 0);
 *  - before an inflection (始まり、ます), between a noun and its copula
 *    (同僚、なんだ) and between 「ような」 and its noun;
 *  - a final that stops on a form that carries on (…ましたが / …して) ends in
 *    「、」 instead of 「。」.
 */
#ifndef SHERPA_EMBED_ASR_PUNCT_TIDY_HPP_
#define SHERPA_EMBED_ASR_PUNCT_TIDY_HPP_

#include <string>
#include <vector>

namespace sherpa_embed_asr {

class NgramScorer;

struct KeptMark {
  size_t after = 0;   /* after this many plain characters of the model's input */
  std::u32string mark;
};

struct PunctInput {
  std::string text;          /* the model's input */
  std::vector<float> times;  /* its char times (one per plain character) */
  std::vector<KeptMark> kept;
};

/** raw: the recognizer's text; times: one per PlainChars(raw) character (may be empty). */
PunctInput PreparePunctInput(const std::string& raw, const std::vector<float>& times);

/** The kept symbols back into the punctuated text. */
std::string RestoreKeptMarks(const std::string& punctuated, const std::vector<KeptMark>& kept);

/** Commas out where a reader finds them wrong. lm may be null (then only
 *  the inflection / ような rules); threshold: log-likelihood difference
 *  (with − without) below which a comma goes (e.g. −6; 0 or more = off). */
std::string TidyMarks(const std::string& text, const NgramScorer* lm, double threshold);

}  // namespace sherpa_embed_asr

#endif  /* SHERPA_EMBED_ASR_PUNCT_TIDY_HPP_ */

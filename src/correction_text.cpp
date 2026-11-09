/**
 * @file correction_text.cpp
 * @brief Pure helpers of the correction suggestions (no engine, no LLM).
 */
#include <algorithm>
#include <vector>

#include "sherpa_embed_asr/correction.hpp"
#include "sherpa_embed_asr/textpost.hpp"
#include "sherpa_embed_asr/turns.hpp"

namespace sherpa_embed_asr {

int32_t CharEditDistance(const std::string& a, const std::string& b) {
  const std::u32string x = Utf8ToU32(a), y = Utf8ToU32(b);
  std::vector<int32_t> prev(y.size() + 1), cur(y.size() + 1);
  for (size_t j = 0; j <= y.size(); ++j) prev[j] = static_cast<int32_t>(j);
  for (size_t i = 1; i <= x.size(); ++i) {
    cur[0] = static_cast<int32_t>(i);
    for (size_t j = 1; j <= y.size(); ++j)
      cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x[i - 1] != y[j - 1] ? 1 : 0)});
    std::swap(prev, cur);
  }
  return prev[y.size()];
}

bool AcceptSuggestion(const std::string& original, const std::string& suggestion) {
  if (suggestion.empty() || suggestion == original) return false;
  /* it cannot hear the audio: a suggestion that rewrites much of the
   * sentence (or answers with an explanation) is not a correction */
  const int32_t n = Utf8Length(original);
  return CharEditDistance(original, suggestion) <= std::max<int32_t>(2, (3 * n) / 10);
}

std::string MarkLowConfidence(const std::vector<AsrToken>& tokens, double threshold) {
  std::string out;
  bool open = false, any = false;
  for (const AsrToken& t : tokens) {
    const bool low = t.has_logprob && t.logprob < threshold && !TrimAscii(t.text).empty();
    if (low && !open) {
      out += u8"【";
      open = true;
      any = true;
    } else if (!low && open) {
      out += u8"】";
      open = false;
    }
    out += t.text;
  }
  if (open) out += u8"】";
  return any ? out : std::string();
}

}  // namespace sherpa_embed_asr
